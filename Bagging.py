import matplotlib.pyplot as plt 
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score
from sklearn.svm import SVC 
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.linear_model import LogisticRegression 
import pandas as pd 
import numpy as np 
import streamlit as st

#load the dataset 
x,y = load_breast_cancer(return_X_y=True)
data = pd.DataFrame(x[:,0:2], columns=["mean_radius", "mean_texture"])

#split the dataset into training and testing sets 
x_train, x_test, y_train, y_test = train_test_split(data, y, test_size=0.2, random_state=42)

#initialize the base classifiers 
def get_model(model,num_models,sample,boolean):
    bag = BaggingClassifier(
     estimator = model,
     n_estimators = num_models,
     max_samples = sample,
     bootstrap = boolean,
     random_state=42
    )
    return bag

#streamlit app
st.title("Bagging Classifier Demo")
st.write("Graph 👉")
plt.figure(figsize=(10,6))
plt.scatter(data["mean_radius"], data["mean_texture"], c=y, cmap='viridis', edgecolor='k')
st.pyplot(plt)


st.sidebar.title("Model Parameters")
model = st.sidebar.selectbox("Select Model",["Decision_Tree","SVM","KNN","Logistic_Regression"])
num_models = st.sidebar.number_input("What is the estimator")
sample = st.sidebar.slider("Sample Size (%)", 1, 100, 20)/100
boolean = st.sidebar.radio("Bootstrap Samples", ("True", "False"))

button = st.sidebar.button("Run Model")

if button:
    if model and num_models and sample and boolean:
        if model == "Decision_Tree":
              model1 = DecisionTreeClassifier()
              bag = get_model(model1, int(num_models), float(sample), bool(boolean))
              model1.fit(x_train, y_train)
             
        elif model == "SVM":
                model1 = SVC()
                bag = get_model(model1, int(num_models), float(sample), bool(boolean))
                model1.fit(x_train, y_train)
        elif model == "KNN":
                model1 = KNeighborsClassifier()
                bag = get_model(model1, int(num_models), float(sample), bool(boolean))
                model1.fit(x_train, y_train)
        elif model == "Logistic_Regression":
                model1 = LogisticRegression()
                bag = get_model(model1, int(num_models), float(sample), bool(boolean))
                model1.fit(x_train, y_train)

        st.markdown("## Output: 🫡")
        #fit the model 
        bag.fit(x_train,y_train)
        st.sidebar.markdown(f"### Model accuracy:{accuracy_score(y_test,bag.predict(x_test))}")
        #scatter plot of acutal test data 
        plt.scatter(data.iloc[:, 0], data.iloc[:, 1], c=y, cmap='viridis', edgecolor='k',s=40)
        col1, col2 = st.columns(2)
        col1.pyplot(plt)
        #create a mesh grid 
        x_min, x_max = data.iloc[:,0].min() - 1, data.iloc[:,0].max() + 1
        y_min, y_max = data.iloc[:,1].min() - 1, data.iloc[:,1].max() + 1 
        #create a mesh grid
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),np.arange(y_min, y_max, 0.01))
        
        #predict over the grid 
        z = bag.predict(np.c_[xx.ravel(), yy.ravel()])
        z = z.reshape(xx.shape)
        
        #plot decision boundary
        plt.contourf(xx, yy, z, alpha=0.3, cmap="viridis")
        col2.pyplot(plt)


        #Comparing both the models 
        st.markdown("### Comparing the Bagging Model VS Single Model🤷‍♂️")
        col3, col4 = st.columns(2)
        with col3:
              st.pyplot(plt)
              st.write("#### Accuracy of Bagging Model:", accuracy_score(y_test, bag.predict(x_test)))
        #plot the decision boundary of the single model
        z_model = model1.predict(np.c_[xx.ravel(), yy.ravel()])
        z_model = z_model.reshape(xx.shape)

        plt.contourf(xx, yy, z_model, alpha=0.3, cmap="viridis")
        with col4:
              st.pyplot(plt)
              st.write("#### Accuracy of Single Model:", accuracy_score(y_test, model1.predict(x_test)))
        