
# Protein Function Classification Using Random Forest

## 1. Project Overview

This project implements a machine learning approach to classify proteins into two enzyme functional classes using protein sequence information:

- EC1- Oxidoreductases
- EC2- Transferases

The program uses a Random Forest classifier based on protein sequence length and amino acid composition.

The main objective is to investigate whether sequence-derived features can distinguish between these two enzyme classes.

## 2. Software Requirements

The software was developed using Python 3.13.7.
Required external libraries:

- pandas 2.3.3
- scikit-learn 1.9.1

Install the required libraries using:

```bash
python -m pip install -r requirements.txt
```

## 3. Input Data

Protein datasets were obtained from the UniProt Knowledgebase.

The software accepts tab-separated values (TSV) files containing the following required columns:

- Entry
- EC number
- Sequence

The two input datasets must represent EC1 and EC2 proteins.

The program removes proteins that do not belong exclusively to the expected top-level EC class.

Reviewed human and mouse protein datasets were used to evaluate software functionality and reusability.

## 4. Project Structure

File or directory and Description 

1.main.py - Controls the complete classification workflow 

2.data_processing.py - Reads, validates and cleans input data 

3.feature_extraction.py - Extracts numerical sequence features 

4.model.py - Handles model training, prediction, evaluation, cross-validation and prediction export 

5.data/ - Contains biological and artificial test datasets 

6.tests/ - Contains automated unit tests 

7.requirements.txt | Lists required external Python libraries 

8.README.md | Provides software documentation and user instructions 

## 5. Algorithm Workflow

1.Read the input datasets.

2.Validate file formats, columns and protein sequences.

3.Identify top-level EC classes.

4.Clean and label the datasets.

5.Extract sequence length and amino acid frequencies.

6.Construct the numerical feature table.

7.Perform a stratified training and testing split.

8.Train the Random Forest classifier.

9.Predict protein functional classes.

10.Evaluate classification performance.

11.Export individual protein predictions.

The feature table contains 22 features:
- Protein sequence length
- Frequencies of the 20 standard amino acids
- Frequency of selenocysteine (U)

## 6. Running the Program

Run all commands from the main project directory.

### 6.1 Standard Classification

```bash
python main.py --ec1 data/ec1.tsv --ec2 data/ec2.tsv --output human_predictions.csv
```

### 6.2 Classification with Balanced Class Weighting

```bash
python main.py --ec1 data/ec1.tsv --ec2 data/ec2.tsv --class-weight balanced --output human_balanced_predictions.csv
```

### 6.3 Classification Using Mouse Proteins

```bash
python main.py --ec1 data/mouse_ec1.tsv --ec2 data/mouse_ec2.tsv --output mouse_predictions.csv
```

### 6.4 Compare Class Weighting Strategies

```bash
python main.py --ec1 data/ec1.tsv --ec2 data/ec2.tsv --compare-weights
```

-This option performs five-fold stratified cross-validation using only the training data.
-It compares weighted and unweighted Random Forest models without evaluating the testing data or exporting individual predictions.

The comparison includes:
- Accuracy
- Balanced accuracy
- Macro F1-score
- Oxidoreductase recall

## 7. User-Configurable Parameters

Parameter and Description and Default 

--ec1 - Path to EC1 dataset - Required 
--ec2 - Path to EC2 dataset - Required 
--trees - Number of decision trees - 100 
--test-size - Testing data proportion - 0.20 -
--seed - Random seed - 123 
--output - Output CSV filename - predictions.csv 
--class-weight - none or balanced - none 
--compare-weights - Enable cross-validation comparison - Disabled 

Example using custom parameters:

```bash
python main.py --ec1 data/ec1.tsv --ec2 data/ec2.tsv --trees 200 --test-size 0.30 --seed 123 --output custom_predictions.csv
```

To display all available arguments:

```bash
python main.py --help
```

## 8. Output

The program displays:

- Original and cleaned dataset sizes
- Class distributions
- Feature table dimensions
- Training and testing dataset sizes
- Model configuration
- Accuracy
- Balanced accuracy
-Confusion matrix
-Classification report

The prediction CSV file contains four columns:

Entry - UniProt protein identifier 
Actual_Class - Actual protein functional class 
Predicted_Class - Predicted protein functional class 
Correct - Indicates whether the prediction is correct 

Existing output files are not overwritten. Choose a new output filename when repeating an analysis.

## 9. Error Handling
The program includes error handling for:

- Missing input files
- Unsupported file formats
- Empty datasets
- Missing required columns
- Invalid protein sequences
- Invalid model parameters
- Existing output files
- Output file writing errors

Descriptive error messages are displayed to help users identify and resolve problems.

## 10. Software Testing
Automated unit tests are provided for data processing and feature extraction.

Run the unit tests using:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The software was also exercised using artificial datasets and two real biological datasets.

### Biological Dataset Summary

Property                    Human                  Mouse 

Original EC1 proteins        560                    559 
Original EC2 proteins       1872                   1806 
Cleaned EC1 proteins         525                    522 
Cleaned EC2 proteins        1755                   1700 
Total cleaned proteins      2280                   2222 
Number of features            22                     22 
Training proteins           1824                   1777 
Testing proteins             456                    445 

## 11. Results

### 11.1 Classification Performance

Dataset and model                Accuracy         Balanced accuracy 

Human - unweighted                 81.80%               63.48% 
Human - balanced                   82.68%               72.39% 
Mouse - unweighted                 80.67%               61.68% 

### 11.2 Cross-Validation Results

Five-fold stratified cross-validation was performed using the human training dataset to compare class weighting strategies.

Metric                       Unweighted            Balanced 

Mean accuracy                   80.59%              79.49% 
Mean balanced accuracy          59.78%              66.07% 
Mean macro F1-score             61.00%              67.58% 
Mean EC1 recall                 21.19%              41.19% 

The balanced model demonstrated improved balanced accuracy, macro F1-score and minority-class recall during cross-validation.

### 11.3 Final Human Model Performance

Metric                     Unweighted            Balanced 

Accuracy                       81.80%              82.68% 
Balanced accuracy              63.48%              72.39% 
Oxidoreductase recall          29.52%              53.33% 
Transferase recall             97.44%              91.45% 
Correct predictions              373                 377 
Incorrect predictions             83                  79 

The balanced Random Forest model was selected for the final human analysis based on its improved cross-validation balanced accuracy and minority-class recall.

## 12. Limitations

- The biological datasets contain unequal class distributions.
- Amino acid composition does not capture residue order, structural information or functional domains.
- The software currently supports only EC1 and EC2 classification.
- The balanced model still misclassifies some Oxidoreductases.
- Statistical significance of the performance improvement was not established.
- Human and mouse models were trained separately; cross-species prediction ability was not evaluated.
- The balanced model was not evaluated on the mouse dataset.
- Random splitting may place closely related protein sequences in both training and testing datasets.
- The human testing dataset was previously evaluated using the original model.

## 13. Future Improvements

Potential future improvements include:

- Extending classification to additional enzyme classes.
- Including protein structural and functional domain information.
- Exploring additional sequence-derived features.
- Comparing alternative machine learning algorithms.
- Using sequence similarity-based dataset splitting.
- Evaluating performance on additional independent biological datasets.

## 14. Data Source

UniProt Knowledgebase:

https://www.uniprot.org/

Reviewed human (Homo sapiens) and mouse (Mus musculus) protein records were used.

Organism identifiers:
- Homo sapiens: 9606
- Mus musculus: 10090

## 15. Author

N.W.P. Nilmi Chamindika Perera
Bachelor's Programme in Molecular Bioinformatics
University of Skövde, Sweden
Programming Project in Bioinformatics, 2026
