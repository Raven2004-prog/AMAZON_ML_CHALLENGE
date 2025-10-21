Multi-Modal Price Prediction using Fine-Tuned Qwen-VL:
This repository contains the official implementation for a price prediction model that leverages the multi-modal capabilities of the Qwen Vision-Language Model. The project fine-tunes Qwen2.5-VL-7B on catalog data, including textual content and image links, to accurately predict product prices.
Overview
The primary objective of this project is to develop a robust regression model for price prediction. By combining visual and textual data, we can capture a more holistic understanding of a product's features and value. We employ a Parameter-Efficient Fine-Tuning (PEFT) technique called Low-Rank Adaptation (LoRA) to efficiently adapt the large-scale, pre-trained Qwen model to our specific task. The final pipeline involves data pre-processing, model fine-tuning, and inference to generate the final price predictions.

Setup and Installation
To set up the environment and run the code, please follow the steps below. It is highly recommended to use a virtual environment.
Clone the Repository

git clone <your-repository-link>
cd <your-repository-name>
Create and Activate a Virtual Environment (If you want)

python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
 Install Dependencies All required packages are listed in requirements.txt.

pip install -r requirements.txt

Then run qwen_finetuning.ipynb

Then run xgb.ipynb, lgbm.ipynb, catboost.ipynb.

Then we take the average of the results by running Ensemble.ipynb


Execution Workflow
The project is structured into four main stages: Data preprocessing, model fine-tuning, ensembling and inference. Please execute the Jupyter Notebooks in the specified order.
Important: Before running, please verify that the file paths for the input datasets (test.csv) and any output directories are correctly configured within the notebooks to prevent any FileNotFoundError.
Model Fine-Tuning (qwen_finetuning.ipynb)
This notebook contains the complete pipeline for data loading, pre-processing, and fine-tuning the Qwen model.
Execute all cells in this notebook to train the model and save the fine-tuned weights (LoRA adapters) for later use.


Inference and Submission (submission.ipynb)
This notebook loads the fine-tuned model from the previous step to perform inference on the test dataset.
Running this notebook will generate the final output file with the predicted prices.

Detailed Pipeline Methodology
Our solution follows a systematic, multi-stage pipeline, from initial data ingestion to final prediction generation. Each step is carefully designed to ensure data quality and model performance.


1. Data Ingestion and Pre-processing
The process begins with loading the input data from test.csv. This initial phase focuses on cleaning and preparing the dataset for the model.
Data Cleaning: The first step involves identifying and removing any duplicate entries from the dataset. This is a critical step to ensure data integrity and prevent the model from being biased by redundant information.
Target Variable Transformation: The distribution of product prices is often heavily right-skewed. To address this, we apply a natural logarithm transformation (ynew​=log(yprice​)) to the price column. This helps in normalizing the target distribution, which stabilizes variance and significantly improves the performance and convergence of regression models during training.


2. Model Selection and Prompt Engineering
Base Model: We selected Qwen2.5-VL-7B, a powerful, pre-trained, large-scale Vision-Language Model (VLM), as our foundation. Its inherent ability to understand both text and images makes it an ideal candidate for our multi-modal task.
Structured Prompting: For each product, we engineer a structured prompt that synthesizes the textual catalog_content and the corresponding image link. This combined input format allows the model to leverage both modalities simultaneously to make a more informed prediction.
3. Parameter-Efficient Fine-Tuning (PEFT) with LoRA
To adapt the massive pre-trained model to our specific price prediction task without the prohibitive computational cost of full fine-tuning, we employ a state-of-the-art PEFT method.
Low-Rank Adaptation (LoRA): We utilize LoRA, which works by freezing the original weights of the VLM and injecting smaller, trainable low-rank matrices into the transformer layers. We specifically target the final few layers of the model for adaptation, as these layers typically capture higher-level, task-specific features. This approach drastically reduces the number of trainable parameters, leading to faster training, lower memory usage, and a reduced risk of catastrophic forgetting.



4. Model Architecture and Training
Custom Regression Head: A custom regression head is appended to the Qwen model's architecture. This head is a simple neural network (typically one or more linear layers) that takes the high-dimensional feature embeddings from the VLM's final layer and maps them to a single continuous output value—the predicted log-transformed price.
Training Loop: The model, configured with the frozen base, trainable LoRA adapters, and the regression head, is then fine-tuned for three epochs. During training, the model's performance is evaluated against a loss function (e.g., Mean Squared Error) that computes the difference between the true and predicted log-prices. An optimizer, such as AdamW, updates the weights of the LoRA matrices and the regression head to progressively minimize this loss.
5. Inference and Post-processing
Model Inference: Once the training is complete, the fine-tuned model with its optimized LoRA weights is loaded for the inference phase. The test data is passed through the same pre-processing pipeline, and the model generates a price prediction for each item.
Inverse Transformation: The model's raw output is in the log-transformed scale. A crucial final step is to apply the inverse transformation (exponentiation, yprice​=eynew​) to the predictions. This converts the prices back to their original monetary scale.
Final Output: The final, correctly scaled price predictions are then compiled and saved to a submission file in the required format.

