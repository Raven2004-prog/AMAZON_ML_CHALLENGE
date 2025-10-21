import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from PIL import Image
from io import BytesIO
import requests
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pad_sequence
from torch.cuda.amp import GradScaler
from torch.amp import autocast


class PriceDataset(Dataset):

    def __init__(self, df, processor, image_cache_dir="image_cache"):
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.image_cache_dir = image_cache_dir
        os.makedirs(self.image_cache_dir, exist_ok=True)

    def __len__(self):
        return len(self.df)

    def _download_image(self, url, sample_id):
        filename = "".join(c for c in str(sample_id) if c.isalnum()) + ".jpg"
        cache_path = os.path.join(self.image_cache_dir, filename)
        
        try:
            if not os.path.exists(cache_path):
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                img = Image.open(BytesIO(response.content)).convert("RGB")
                img.save(cache_path)
            else:
                img = Image.open(cache_path).convert("RGB")
            
            img = img.resize((224, 224))
            return img
        except (requests.exceptions.RequestException, IOError) as e:
            print(f"Warning: Could not download or process image for sample {sample_id}. Error: {e}. Returning a placeholder.")
            return Image.new('RGB', (224, 224), (0, 0, 0))


    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample_id = row['sample_id']
        catalog_content = row['catalog_content']
        image_url = row['image_link']
        price = torch.tensor(row['price'], dtype=torch.float32)

        image = self._download_image(image_url, sample_id)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"Catalog: {catalog_content}\nInstruction: Encode product for price prediction."}
                ]
            }
        ]
        # apply_chat_template creates the full prompt string with necessary special tokens
        text_prompt = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False # Not generating text, so this is false
        )

        # Use the processor to prepare both text and image for the model
        # This returns all necessary inputs, including 'image_grid_thw'
        inputs = self.processor(text=text_prompt, images=image, return_tensors="pt")
        # The processor adds a batch dimension, which we remove for the dataset item
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}

        # Add price to the dictionary of inputs
        inputs['price'] = price
        
        return inputs

try:
    csv_file = 'train.csv'
    df = pd.read_csv(csv_file)
    # FIX: Ensure catalog content is always a string to prevent errors
    df['catalog_content'] = df['catalog_content'].fillna('')
    
except FileNotFoundError:
    print("Error: train.csv not found. Please ensure the file is at the correct path.")
    # Create a dummy dataframe for demonstration purposes if the file is not found
    data = {
        'sample_id': range(10),
        'catalog_content': [f'Product {i}' for i in range(10)],
        'image_link': ['https://placehold.co/600x400/EEE/31343C?text=Product' for _ in range(10)],
        'price': [10.5 * (i+1) for i in range(10)]
    }
    df = pd.DataFrame(data)
    print("Using a dummy dataframe for demonstration.")


train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# ---------------------------
# 3️⃣ Processor + Model
# ---------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Determine the torch dtype based on device capability
compute_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=compute_dtype,
    device_map="auto",
    trust_remote_code=True
)

def collate_fn(batch):
    # Separate the different components of the batch
    input_ids = [item['input_ids'] for item in batch]
    attention_mask = [item['attention_mask'] for item in batch]
    pixel_values = torch.stack([item['pixel_values'] for item in batch])
    prices = torch.stack([item['price'] for item in batch])
    image_grid_thw = torch.stack([item['image_grid_thw'] for item in batch])


    # Pad input_ids and attention_mask to the length of the longest sequence in the batch
    input_ids = pad_sequence(input_ids, batch_first=True, padding_value=processor.tokenizer.pad_token_id)
    attention_mask = pad_sequence(attention_mask, batch_first=True, padding_value=0)

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'pixel_values': pixel_values,
        'image_grid_thw': image_grid_thw,
        'price': prices
    }

# ---------------------------
# 5️⃣ Regression Head + LoRA Configuration
# ---------------------------
# Freeze all parameters of the base model
for param in model.parameters():
    param.requires_grad = False

# Add a deeper, custom regression head on top of the model
# It is initialized in float32 by default for numerical stability
hidden_dim = 512 # Intermediate dimension for the regression head
model.regression_head = nn.Sequential(
    nn.Linear(model.config.hidden_size, hidden_dim),
    nn.ReLU(),
    nn.Linear(hidden_dim, 1)
).to(device)

model.regression_head = torch.compile(model.regression_head)

# Configure LoRA (Low-Rank Adaptation) to efficiently fine-tune the model.
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"], # Target more layers for better adaptation
    use_dora=True,
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 1

train_dataset = PriceDataset(train_df, processor)
test_dataset = PriceDataset(test_df, processor)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=16,       # depends on your CPU cores
    pin_memory=True,      # speeds up host→device transfer
    persistent_workers=True
)
# Evaluation does not require gradients, so a larger batch size can often be used.
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE * 2, shuffle=False, collate_fn=collate_fn)


optimizer = torch.optim.SGD(model.parameters(), lr=5e-5)
scaler = GradScaler(enabled=(device == 'cuda'))

# --- NEW: Define the WeightedHuberLoss class ---
class WeightedHuberLoss(nn.Module):
    def __init__(self, p=1.0, eps=1e-3, clip_max=100.0, delta=1.0, reduction='mean'):
        super().__init__()
        self.p, self.eps, self.clip_max, self.reduction = p, eps, clip_max, reduction
        self.huber_loss = nn.HuberLoss(reduction='none', delta=delta)
    def forward(self, preds, target):
        w = torch.clamp(1.0 / (target + self.eps).pow(self.p), max=self.clip_max)
        loss = w * self.huber_loss(preds, target)
        return loss.mean() if self.reduction == 'mean' else loss.sum()

# --- NEW: Instantiate the loss function ---
criterion = WeightedHuberLoss().to(device)

# ---------------------------
# 8️⃣ Training & Evaluation Loop
# ---------------------------
num_epochs = 5

for epoch in range(num_epochs):
    model.train()
    loop = tqdm(train_loader, leave=True)
    total_loss = 0
    for i, batch in enumerate(loop):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        pixel_values = batch['pixel_values'].to(device)
        image_grid_thw = batch['image_grid_thw'].to(device)
        prices = batch['price'].to(device)
        
        with autocast(device, dtype=compute_dtype, enabled=(device == 'cuda')):
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                output_hidden_states=True
            )

            last_hidden_state = outputs.hidden_states[-1]
            

            last_token_indices = attention_mask.sum(dim=1) - 1
            pooled_embedding = last_hidden_state[
                torch.arange(last_hidden_state.shape[0], device=device), last_token_indices
            ]

    
            preds = model.regression_head(pooled_embedding).squeeze(-1)

            # --- CHANGED: Use the new WeightedHuberLoss ---
            loss = criterion(preds, prices)
        
        loss = loss / GRADIENT_ACCUMULATION_STEPS
        
        scaler.scale(loss).backward()

        if (i + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            scaler.step(optimizer)
            
            scaler.update()
            
            optimizer.zero_grad()
        
        total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
        loop.set_description(f"Epoch {epoch+1}/{num_epochs}")
        loop.set_postfix(loss=loss.item() * GRADIENT_ACCUMULATION_STEPS)

    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            image_grid_thw = batch['image_grid_thw'].to(device)
            prices = batch['price'].to(device)

            # FIX: Use modern autocast syntax
            with autocast(device, dtype=compute_dtype, enabled=(device == 'cuda')):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    output_hidden_states=True
                )
                
                last_hidden_state = outputs.hidden_states[-1]
                last_token_indices = attention_mask.sum(dim=1) - 1
                pooled_embedding = last_hidden_state[
                    torch.arange(last_hidden_state.shape[0], device=device), last_token_indices
                ]
                
                preds = model.regression_head(pooled_embedding).squeeze(-1)

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(prices.cpu().tolist())

    all_preds = torch.tensor(all_preds)
    all_targets = torch.tensor(all_targets)
    
    # Calculate SMAPE, adding a small epsilon to prevent division by zero
    epsilon = 1e-8
    smape_val = 100 * torch.mean(2 * torch.abs(all_preds - all_targets) / (torch.abs(all_targets) + torch.abs(all_preds) + epsilon))
    print(f"\nEpoch {epoch+1} | Avg Train Loss: {total_loss / len(train_loader):.4f} | Test SMAPE: {smape_val:.4f}%\n")

    # ---------------------------
    # 9️⃣ Saving the Model Every Epoch
    # ---------------------------
    print(f"--- Saving model checkpoint for epoch {epoch+1} ---")
    output_dir = f"./why/price_predictor_epoch_{epoch+1}"
    os.makedirs(output_dir, exist_ok=True)

    # Save the LoRA adapters and the adapter configuration from the PEFT model
    model.save_pretrained(output_dir)

    # Save the custom regression head's state dictionary
    torch.save(model.regression_head.state_dict(), os.path.join(output_dir, "regression_head.pth"))

    # Save the processor for easy reloading in the future
    processor.save_pretrained(output_dir)

    print(f"✅ Model for epoch {epoch+1} saved to {output_dir}")


# ---------------------------
# 1️⃣0️⃣ Inference Function
# ---------------------------
def predict_price(catalog_content, image_url):
    """Predicts the price for a single product given its details and image URL."""
    model.eval()
    
    # Download and process the image
    try:
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content)).convert("RGB")
        image = image.resize((224, 224))
    except (requests.exceptions.RequestException, IOError) as e:
        print(f"Error fetching image for prediction: {e}")
        return None

    # --- FIX: Use the processor's chat template for inference ---
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": (
                        "<task_description>"
                        "You are a feature extractor for a price prediction model. Analyze the product's image and text description. "
                        "Focus on details that influence market value, such as brand, quantity (e.g., pack size), materials, and perceived quality. "
                        "Generate a numerical representation optimized for price regression."
                        "</task_description>"
                        "<product_catalog_info>"
                        f"{catalog_content}"
                        "</product_catalog_info>"
                    )
                }
            ]
        }
    ]

    text_prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    
    # Prepare inputs using the processor
    inputs = processor(text=text_prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        # FIX: Use modern autocast syntax
        with autocast(device, dtype=compute_dtype, enabled=(device == 'cuda')):
            # The inference forward pass now correctly mirrors the training loop.
            outputs = model(
                input_ids=inputs['input_ids'],
                attention_mask=inputs['attention_mask'],
                pixel_values=inputs['pixel_values'].to(device),
                image_grid_thw=inputs['image_grid_thw'],
                output_hidden_states=True
            )
            last_hidden_state = outputs.hidden_states[-1]
            
            last_token_indices = inputs['attention_mask'].sum(dim=1) - 1
            pooled_embedding = last_hidden_state[
                torch.arange(last_hidden_state.shape[0], device=device), last_token_indices
            ]
            
            pred = model.regression_head(pooled_embedding).squeeze(-1).item()
        
    return pred

# Example usage:
print("\n--- Running Inference Example ---")
# Note: This will use the model from the last trained epoch
example_content = "La Victoria Green Taco Sauce Mild, 12 Ounce (Pack of 6)"
example_url = "https://m.media-amazon.com/images/I/51mo8htwTHL.jpg"
price_pred = predict_price(example_content, example_url)

if price_pred is not None:
    print(f"Predicted price for '{example_content}': ${price_pred:.2f}")