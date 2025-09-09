import pandas as pd
import numpy as np

titanicUrl = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
titanicDf = pd.read_csv(titanicUrl)


#print(titanicDf[""].max())

#titanicDf.head()

#preprocessing


medianAge = titanicDf["Age"].median()

titanicDf["Sex"] = titanicDf["Sex"].map({"female": 1, "male": 0})

titanicDf["Age"] = titanicDf["Age"].fillna(medianAge)




from sklearn.model_selection import train_test_split

features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch']
X = titanicDf[features]
y = titanicDf['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(X_train.shape)
print(X_test.shape)




from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)



from sklearn.metrics import accuracy_score

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

#print(f"Accuracy: {accuracy * 100:.2f}%")




name = input("What is your name? ")
pclass = int(input("What would be your passenger class? (1-3) "))
sex_input = input("What is your gender? (F/M) ").upper()
sex = 1 if sex_input == "F" else 0
age = int(input("What is your age? "))
sibsp = int(input("How many siblings/spouses do you have on board? "))
parch = int(input("How many parents/children do you have on board? "))

print("\nWOULD YOU SURVIVE THE TITANIC?")
print(f"Name: {name}")
print(f"Pclass: {pclass}")
print(f"Sex: {'Female' if sex == 1 else 'Male'}")
print(f"Age: {age}")
print(f"SibSp: {sibsp}")
print(f"Parch: {parch}")


personDataForDf = {
    'Pclass': [pclass],
    'Sex': [sex],
    'Age': [age],
    'SibSp': [sibsp],
    'Parch': [parch]
}
personDf = pd.DataFrame(personDataForDf)


prediction = model.predict(personDf)[0]
probability = model.predict_proba(personDf)[0][1]

print(f"\nPrediction: {'Survived' if prediction == 1 else 'Did not survive'}")
print(f"Survival Probability: {probability * 100:.2f}%")