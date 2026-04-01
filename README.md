🏦 Loan Approval Prediction System
📌 Project Overview
This project predicts whether a loan application will be approved or not using machine learning. The dataset contains applicant details such as income, credit history, education, and property area.
🎯 Objective
To build a classification model that can assist financial institutions in making loan approval decisions based on applicant data.
📊 Dataset Features
ApplicantIncome
CoapplicantIncome
LoanAmount
Loan_Amount_Term
Credit_History
Gender
Married
Dependents
Education
Self_Employed
Property_Area
⚙️ Steps Performed
Data Cleaning
Handled missing values using mean (numerical) and mode (categorical)
Data Preprocessing
Converted categorical variables using one-hot encoding
Removed unnecessary columns (Loan_ID, Unnamed)
Model Building
Logistic Regression
Random Forest Classifier
Model Evaluation
Used Accuracy Score for evaluation
📈 Results
Model
Accuracy
Logistic Regression
0.828
Random Forest
0.777
🔍 Key Insights
Credit_History showed highest correlation with loan approval
Removing Credit_History did not significantly affect accuracy
Scaling did not improve Logistic Regression performance
Logistic Regression outperformed Random Forest due to:
small dataset size
simple feature relationships
🧠 Conclusion
A simple model like Logistic Regression performed best for this dataset. This shows that model selection should depend on data complexity rather than choosing more powerful algorithms blindly.
🚀 Future Improvements
Try Gradient Boosting models
Hyperparameter tuning
Use larger dataset
Deploy model using API
