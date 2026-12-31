\# Cognitive-Utility-Aware Adaptive XAI for Personalized Explanation Selection



An ML-based Explainable Artificial Intelligence (XAI) framework for credit risk prediction that adaptively selects explanations based on user intent, explanation fidelity, preferences, cognitive cost, and complexity.



\## Overview



Machine learning models can make predictions, but understanding why a prediction was made is equally important, especially in sensitive applications such as credit risk assessment.



This project introduces an adaptive explanation selection framework that provides personalized explanations for credit risk predictions. Instead of presenting every explanation method to every user, the framework selects the most suitable explanation according to the user's requirements and preferences.



\## Objectives



\- Develop a machine learning model for credit risk prediction.

\- Integrate multiple explainability techniques.

\- Adapt explanation selection according to user intent and preferences.

\- Balance explanation utility, fidelity, cognitive cost, and complexity.

\- Incorporate user feedback to improve future explanation preferences.



\## Technologies Used



| Category | Technologies |

|---|---|

| Programming Language | Python |

| Machine Learning | Scikit-learn |

| Explainable AI | SHAP, LIME |

| Data Processing | Pandas, NumPy |

| Visualization | Matplotlib |

| Backend | FastAPI |

| Database | SQLite |

| Frontend | HTML, CSS, JavaScript |

| Testing | Pytest |



\## Machine Learning Model



\*\*Algorithm:\*\* Random Forest Classifier



\*\*Dataset:\*\* German Credit Dataset



\- Records: 1,000

\- Input attributes: 20

\- Application: Credit risk classification



The model predicts credit risk categories and provides explanations to help users understand the predictions.



\## Explanation Methods



The framework integrates six explanation methods:



1\. \*\*Simple Summary:\*\* Presents an easy-to-understand explanation.

2\. \*\*Feature Importance:\*\* Identifies important features influencing predictions.

3\. \*\*SHAP:\*\* Explains feature contributions using SHAP values.

4\. \*\*LIME:\*\* Provides locally interpretable explanations.

5\. \*\*Counterfactual Explanation:\*\* Shows changes that could lead to a different prediction.

6\. \*\*Technical Explanation:\*\* Provides detailed technical information.



\## Adaptive Explanation Selection



The framework evaluates candidate explanations using five factors:



\- Utility

\- Fidelity

\- User Preference

\- Cognitive Cost

\- Structural Complexity



The configured objective weights are:



| Factor | Weight |

|---|---:|

| Utility | 0.35 |

| Fidelity | 0.25 |

| Preference | 0.20 |

| Cognitive Cost | 0.15 |

| Complexity | 0.05 |



The framework supports three explanation modes:



\- \*\*FULL:\*\* Provides all available explanation methods.

\- \*\*STATIC:\*\* Uses a fixed explanation selection strategy.

\- \*\*ADAPTIVE:\*\* Selects explanations dynamically based on the evaluation criteria.



SQLite is used to maintain user feedback and explanation preferences. Feedback updates personalization preferences rather than retraining the Random Forest model.



\## Reported Experimental Results



The following are the research-reported model evaluation results configured in the project:



| Metric | Result |

|---|---:|

| Accuracy | 73.0% |

| Precision (Good Credit) | 83.1% |

| Recall (Good Credit) | 77.1% |

| F1-Score (Good Credit) | 80.0% |

| ROC-AUC | 0.792 |



These values represent the reported evaluation results, not a guarantee of identical results across different environments or reruns.
## Application Screenshots

### 1. Framework Overview
![Framework Overview](screenshots/01-framework-overview.webp)

### 2. Credit Risk Prediction
![Credit Risk Prediction](screenshots/02-credit-risk-prediction.webp)

### 3. Six Explanation Methods
![Explanation Methods](screenshots/03-six-explanation-methods.webp)

### 4. Feedback-Based Personalization
![Feedback Personalization](screenshots/04-feedback-personalization.webp)

### 5. Adaptive Explanation Selection
![Adaptive Selection](screenshots/05-adaptive-selection.webp)

### 6. Research Dashboard and Empirical Analytics
![Research Dashboard](screenshots/06-research-dashboard.webp)



\## Project Structure



```text

adaptive-xai-selection-framework/

│

├── app/

│   ├── explanations/

│   │   ├── counterfactual\_explainer.py

│   │   ├── importance\_explainer.py

│   │   ├── lime\_explainer.py

│   │   ├── shap\_explainer.py

│   │   ├── summary\_explainer.py

│   │   └── technical\_explainer.py

│   │

│   ├── config.py

│   ├── db.py

│   ├── main.py

│   ├── ml\_pipeline.py

│   ├── personalization.py

│   └── selector.py

│

├── data/

│   └── german\_credit.csv

│

├── static/

│   ├── app.js

│   ├── index.html

│   └── styles.css

│

├── tests/

│   ├── test\_api.py

│   ├── test\_explanations.py

│   ├── test\_personalization.py

│   ├── test\_pipeline.py

│   └── test\_selector.py

│

├── requirements.txt

├── run.py

└── .gitignore

```



\## Installation and Execution



\*\*1. Clone the repository\*\*



```bash

git clone https://github.com/Hithashree028/adaptive-xai-selection-framework.git

```



\*\*2. Navigate to the project directory\*\*



```bash

cd adaptive-xai-selection-framework

```



\*\*3. Create a virtual environment\*\*



```bash

python -m venv venv

```



\*\*4. Activate the environment\*\*



Windows:



```bash

venv\\Scripts\\activate

```



\*\*5. Install dependencies\*\*



```bash

pip install -r requirements.txt

```



\*\*6. Run the application\*\*



```bash

python run.py

```



Use the application address displayed in the terminal.



\## Testing



Run the test suite using:



```bash

pytest -v

```



\## Research Contribution



This project explores cognitive-utility-aware adaptive explanation selection, aiming to make machine learning explanations more personalized, useful, and understandable.



\*\*Research Chapter:\*\* Cognitive-Utility-Aware Adaptive XAI for Personalized Explanation Selection.



\## Dataset Attribution



The project uses the German Credit dataset. Original dataset source:



https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data



Please refer to the original dataset documentation and applicable licence conditions.



\## Author



\- Hithashree H H



\*\*Department of Computer Science and Engineering (AI \& ML)\*\*  

Dayananda Sagar University



\---



\*An Explainable AI research project focused on personalized and adaptive machine learning explanations.\*

