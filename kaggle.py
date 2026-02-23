import kagglehub

# This will prompt you to enter your Kaggle username and API key manually
kagglehub.login()

# Download the latest version of the VisDrone dataset
# Using the handle from your screenshot
path = kagglehub.dataset_download("banuprasadb/visdrone-dataset")

print("Path to dataset files:", path)