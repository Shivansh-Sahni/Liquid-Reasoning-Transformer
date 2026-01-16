import kagglehub
import os

# Download latest version
path = kagglehub.dataset_download("rohanrao/sudoku")

print("Path to dataset files:", path)

print("moving files to current directory")
os.rename(path+"/sudoku.csv", "sudoku.csv")