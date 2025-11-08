# Covid-19 Testing Game 

A business analytics simulation from **Gamelytics** designed to optimize Covid-19 testing strategies using machine-learning models.  
The goal of this project is to predict which patients should be tested when testing kits are limited — balancing accuracy, efficiency, and cost.  

---

##  Project Overview  
This project simulates a real-world public-health decision problem where testing every individual is infeasible.  
Using historical and synthetic data from the Gamelytics Covid-19 Testing Game, several machine-learning models were trained and compared to identify the most effective allocation of limited tests.

**Key steps:**  
1. Data cleaning and preprocessing (missing value imputation, label encoding, and feature scaling).  
2. Model development using multiple classifiers.  
3. Ensemble modeling and hyperparameter tuning.  
4. Evaluation with accuracy, precision/recall, and ROC metrics.  

---

## ⚙️ Methods & Models  
- **Logistic Regression** – baseline interpretability.  
- **Random Forest** – balanced performance and interpretability.  
- **Gradient Boosting & XGBoost** – best performing ensemble models.  
- **Ensemble Voting Model** – final deployment model.  

---

## Results  
- Achieved **~89% validation accuracy** on testing strategy prediction.  
- Ensemble model outperformed single models by ~6%.  
- Demonstrated the impact of feature selection on model generalization.  

---

## Tech Stack  
`Python` · `Pandas` · `Scikit-Learn` · `XGBoost` · `LightGBM` · `Matplotlib` · `Seaborn`  

---

##  Repository Structure  

covid19-testing-game/
│
├── README.md
│
├── scripts/
│ └── covid_testing_model.py
│
├── models/
│ ├── ensemble_model.pkl
│ └── gradient_boosting_model.pkl
│
├── data/
│ └── covid_game_data.xlsx # sample or placeholder dataset
│
└── docs/
└── covid19_testing_game_description.pdf

Author

Zuhair Saeed
Finance & Business Analytics · Saint Louis University