# Video Script — Disease Prediction from Medical Data

Target length: about 60–90 seconds. Speak slowly and clearly. Record your screen while you talk, or record yourself first and show the screen when mentioned.

## What to show on screen

1. Start on the GitHub repository page or the project folder.
2. Open `main.py` briefly and scroll to the model definitions.
3. Run `python main.py` in the terminal (or show the already-run output if running it live is slow).
4. Show the results table in `README.md`.
5. Show `results/confusion_matrix.png`, then `results/roc_curve.png`.
6. End back on the repository page with the repo link visible.

## Script

> Hello everyone, I am Prachi. This is my CodeAlpha machine learning internship project on disease prediction from medical data.
>
> *[Show the project folder / repository]*
>
> My objective was to predict whether a breast tumour is malignant or benign using medical measurements. I used the Breast Cancer Wisconsin dataset from the UCI Machine Learning Repository, loaded through scikit-learn. It has 569 records and 30 features, such as radius, texture, perimeter, and area of the cell nuclei.
>
> *[Show `main.py` briefly]*
>
> One important step was the target encoding. In scikit-learn, malignant is encoded as zero, so I re-encoded it as one, making malignant the positive class. Then I split the data into training and test sets using a stratified split, and I compared three models: Logistic Regression, Support Vector Machine, and Random Forest.
>
> *[Run `python main.py` or show the terminal output]*
>
> I evaluated the models using accuracy, precision, recall, F1-score, and ROC-AUC for the malignant class.
>
> *[Show the results table in `README.md`]*
>
> The SVM and Random Forest both achieved an F1-score of 0.9630, and the SVM was selected as the best model because of its slightly higher ROC-AUC of 0.9947. Its overall accuracy was 97.37 percent.
>
> *[Show `results/confusion_matrix.png`]*
>
> In the confusion matrix, the SVM correctly identified 39 out of 42 malignant cases and made no false alarms on benign cases in the test set.
>
> *[Show `results/roc_curve.png` briefly, then the repository page]*
>
> The trained model, metrics, and plots are saved in the results folder. This is a learning project and not a medical diagnostic tool. The complete code is available in my GitHub repository, linked in the post. Thank you, CodeAlpha, for this learning opportunity.

## Quick recording checklist

- [ ] Repo link is visible or mentioned at the end.
- [ ] Results table and confusion matrix are shown on screen.
- [ ] Video is roughly 60–90 seconds.
- [ ] Audio is clear; record in a quiet room.
