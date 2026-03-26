import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from kneed import KneeLocator

#calculating error for single linear regression for ploting it after every itteration
def calculate_error(x, y, w, b):
    # total_error = 0
    return np.mean((y - (w * x + b))**2) / 2

#calculating error for multiple linear regression for ploting it after every itteration
def calculate_multivariate_error(X, y, w, b):
    total_error = 0.0
    m = len(X)
    for i in range(m):
        error = float(y[i]) - (np.dot(w, X[i]) + b)  
        total_error += error ** 2
    return float(total_error / (2 * m))

#scaling data to a specific range 
def scale_data(data, realMin = 0, realMax = 1):
    min = data.min()
    max = data.max()
    scaled_data = ((data - min) / (max - min)) * (realMax - realMin) + realMin
    return scaled_data

# general function for linear regression which can be used for single linear regression 
def singleLinearRegresssion(X,Y,lr,epochs):
    w = 0.0
    b = 0.0
    if(X.shape[1] != 1):
        raise ValueError("Input X should have only one feature for single linear regression.")
    if(Y.shape[1] != 1):
        raise ValueError("Input Y should be a column vector for label.")
    if(X.shape[0] != Y.shape[0]):
        raise ValueError("Number of examples in X and Y should be the same.")
    if(epochs <= 0):
        raise ValueError("Number of epochs should be a positive integer.")
    for j in range(epochs):
        Werror = np.mean(((Y - (w * X + b)) * X))
        Berror = np.mean((Y - (w * X + b)))
        w = w + (lr * Werror)
        b = b + (lr * Berror)
    return w, b

# general function for linear regression which can be used for multiple linear regression 
def multipleLinearRegression(X, Y, lr, epochs):
    W = np.zeros(X.shape[1])
    b = 0.0
    if(X.shape[1] < 2):
        raise ValueError("Input X should have at least two features for multiple linear regression.")
    if(Y.shape[1] != 1):
        raise ValueError("Input Y should be a column vector for label.")
    if(X.shape[0] != Y.shape[0]):
        raise ValueError("Number of examples in X and Y should be the same.")
    if(epochs <= 0):
        raise ValueError("Number of epochs should be a positive integer.")
    for j in range(epochs):
        predictions = X @ W + b         
        errors = Y.flatten() - predictions
        W = W + lr * ((X.T @ errors) / len(Y))
        b = b + lr * np.mean(errors)
    return W, b


# general function for linear regression which can be used for both single and multiple linear regression by checking the number of features in the input X
def linear_regression(X, Y, lr, epochs):
    if X.shape[1] == 1:
        return singleLinearRegresssion(X, Y, lr, epochs)
    else:
        return multipleLinearRegression(X, Y, lr, epochs)


# the code plotted and tried different features for different learning rates and number of epochs
df = pd.read_csv("assignment1dataset.csv")
y = np.array(df["Energy Consumption"])


# Plotting error  for different features for different learning rates for all features




features = np.array(df.columns)
features = features[:-1]
colors = ["red", "blue", "green", "orange"]

epochs = 500
initialValueOfLearningRate = 0.0001 # for trial


for i in range(len(features)):
    x = scale_data(df[features[i]]) #scaling the feature before training
    lr = initialValueOfLearningRate # initializing the learning rate at every feature
    errorList = []
    learningRates = []
    for k in range(100):#number of times we want to increase the learning rate
        # initializing the weight and bias to zero as asked in the requirements
        w = 0.0
        b = 0.0 

        for j in range(epochs):
            #calculating the error for weight and bias and updating them according to the gradient descent formula every epoch BGD
            Werror = np.mean(((y - (w * x + b)) * x))
            Berror = np.mean((y - (w * x + b)))
            w = w + (lr * Werror)
            b = b + (lr * Berror)

        # saving the error for every learning rate to plot it
        errorList.append(calculate_error(x, y, w, b))
        learningRates .append(lr)
        lr = lr +0.0001 #incrmenting the learning rate for next itteration
    errorList = np.array(errorList)
    learningRates = np.array(learningRates)
    # finding the optimal learning rate using the elbow method by finding the point of maximum curvature in the error vs learning rate plot
    elbow = KneeLocator(learningRates, errorList, curve="convex", direction="decreasing")
    
    print(f"Optimal learning rate for feature '{features[i]}': {elbow.knee} with error: {errorList[np.where(learningRates == elbow.knee)[0][0]]}")

    plt.plot(learningRates, errorList, color=colors[i], label=features[i])
plt.xlabel("learning rate")
plt.ylabel("error")
plt.title("Error vs Learning Rate")




#loading the data and scaling it for multivariate regression

df2 = pd.read_csv("assignment1dataset.csv")
features = np.array(df2.columns)
features = features[:-1]
for i in range(len(features)):
    df2[features[i]] = scale_data(df2[features[i]])

#building the X and Y matrices for multivariate regression
X = np.array(df2.iloc[0:,0:-1].values)
Y = np.array(df2.iloc[:,-1].values)
Y = Y.reshape(-1,1)



# print("the multivariate regression part")

epochs = 5000 # increased the number of epochs because the error were not decreasing with 500
# but went in a flat line but the same range of learning rate is tried which is from 0.001 to 0.001 +(0.0001*100) which is 0.011
lr = initialValueOfLearningRate
errorList = []
learningRates = []
for i in range(100):
    W = np.array([0.0,0.0,0.0,0.0])
    b = 0.0
    for j in range(epochs):
        predictions = X @ W + b         #the vectorized implementation of the prediction for multivariate regression
        errors = Y.flatten() - predictions
        W = W + lr * ((X.T @ errors) / len(Y)) # the X is transposed to get the dot product with the error vector and then divide by N and then myltiply by the learning rate to get the update for the weights
        b = b + lr * np.mean(errors) # the error is averaged and then multiplied by the learning rate to get the update for the bias
    err = calculate_multivariate_error(X, Y, W, b)
    
    errorList.append(err)
    learningRates.append(lr)
    lr = lr +0.0001
elbow = KneeLocator(learningRates, errorList, curve="convex", direction="decreasing")
if elbow.knee is None:
    print("No optimal learning rate found.")
else:
    idx = np.argmin(np.abs(np.array(learningRates) - elbow.knee)) 
    print(f"Optimal learning rate for all features : {elbow.knee} with error: {errorList[np.where(learningRates == elbow.knee)[0][0]]}")
plt.plot(learningRates, errorList, color="purple", label="all features")



X = np.hstack((np.array(df2.iloc[0:,1:2].values), np.array(df2.iloc[0:,3:4].values)))
Y = np.array(df2.iloc[:,-1].values)
Y = Y.reshape(-1,1)

epochs = 5000 # increased the number of epochs because the error were not decreasing with 500 but went in a flat line but the same range of learning rate is tried which is from 0.0001 to 0.0001 +(0.0001*100) which is 0.0101
lr = initialValueOfLearningRate
errorList = []
learningRates = []
for i in range(100):
    W = np.array([0.0,0.0])
    b = 0.0
    for j in range(epochs):
        predictions = X @ W + b         
        errors = Y.flatten() - predictions
        W = W + lr * ((X.T @ errors) / len(Y))
        b = b + lr * np.mean(errors)
    err = calculate_multivariate_error(X, Y, W, b)
    
    errorList.append(err)
    learningRates.append(lr)
    lr = lr +0.0001
elbow = KneeLocator(learningRates, errorList, curve="convex", direction="decreasing") # finding the elbow
if elbow.knee is None:
    print("No optimal learning rate found.")
else:
    print(f"Optimal learning rate for no.occupants & temp : {elbow.knee} with error: {errorList[np.where(learningRates == elbow.knee)[0][0]]}")
plt.plot(learningRates, errorList, color="cyan", label="no.occupants & temp")

plt.ylim(0,4000000)
plt.legend()
plt.show()












# Plotting error for different features for different epoch numbers for all features




fig, axs = plt.subplots(2, 3, figsize=(20, 15)) # creating subplots for each feature
fig.suptitle("Error vs Epochs with each feature's optimal learning rate")


features = np.array(df.columns)
features = features[:-1]
colors = ["red", "blue", "green", "orange"]
initialEpochsValueForSingleRegression = 100
epochsValue = initialEpochsValueForSingleRegression

lr = 0.0021 #initiating the learning rate with the optimal learning rate I found in the last plot for single linear regression part
for i in range(len(features)):
    epochsValue = initialEpochsValueForSingleRegression
    x = scale_data(df[features[i]])
    errorList = []
    epochs = []
    for k in range(100):#number of times we want to increase the learning rate
        w = 0.0
        b = 0.0
        for j in range(epochsValue):
            Werror = np.mean(((y - (w * x + b)) * x))
            Berror = np.mean((y - (w * x + b)))
            w = w + (lr * Werror)
            b = b + (lr * Berror)
        errorList.append(calculate_error(x, y, w, b))
        epochs.append(epochsValue)
        epochsValue += 25
    errorList = np.array(errorList)
    epochs = np.array(epochs)
    elbow = KneeLocator(epochs, errorList, curve="convex", direction="decreasing")#finding the elbow
    
    print(f"Optimal epochs number for feature '{features[i]}': {elbow.knee} with error: {errorList[np.where(epochs == elbow.knee)[0][0]]}")

    axs[i // 3, i % 3].plot(epochs, errorList, color=colors[i], label=f"{features[i]} \n with learning rate {lr}") #ploting the each feature's error vs epochs in its subplot
    axs[i // 3, i % 3].set_title(f"Error vs Epochs \n for {features[i]}")
    axs[i // 3, i % 3].set_xlabel("epochs")
    axs[i // 3, i % 3].set_ylabel("error")
    axs[i // 3, i % 3].legend()

plt.title("Error vs Epochs")
 #initalizing the epochs inital value higher 
 #because we learned from the last plot of the learning rate that the multivariable takes more epochs to converge
initialepochsValueForMultivariate = 3000
epochsValue = initialepochsValueForMultivariate

df2 = pd.read_csv("assignment1dataset.csv")
features = np.array(df2.columns)
features = features[:-1]
for i in range(len(features)):
    df2[features[i]] = scale_data(df2[features[i]])


X = np.array(df2.iloc[0:,0:-1].values)
Y = np.array(df2.iloc[:,-1].values)
Y = Y.reshape(-1,1)


print("the multivariate regression part")

lr = 0.0004 #initiating the learning rate with the optimal learning rate I found in the last plot
errorList = []
epochs = []
for i in range(100):
    W = np.array([0.0,0.0,0.0,0.0])
    b = 0.0
    for j in range(epochsValue):
        predictions = X @ W + b         
        errors = Y.flatten() - predictions
        W = W + lr * ((X.T @ errors) / len(Y))
        b = b + lr * np.mean(errors)
    err = calculate_multivariate_error(X, Y, W, b)
    errorList.append(err)
    epochs.append(epochsValue)
    epochsValue += 100
elbow = KneeLocator(epochs, errorList, curve="convex", direction="decreasing")
if elbow.knee is None:
    print("No optimal learning rate found.")
else:
    idx = np.argmin(np.abs(np.array(epochs) - elbow.knee)) 
    print(f"Optimal learning rate for all features : {elbow.knee} with error: {errorList[np.where(epochs == elbow.knee)[0][0]]}")
axs[1,1].plot(epochs, errorList, color="purple", label=f"all features \n with learning rate {lr}")
axs[1,1].set_title(f"Error vs Epochs\n for all features")
axs[1,1].set_xlabel("epochs")
axs[1,1].set_ylabel("error")
axs[1,1].legend()


lr = 0.0005 #initiating the learning rate with the optimal learning rate I found in the last plot
X = np.hstack((np.array(df2.iloc[0:,1:2].values), np.array(df2.iloc[0:,3:4].values)))
Y = np.array(df2.iloc[:,-1].values)
Y = Y.reshape(-1,1)
epochsValue = initialepochsValueForMultivariate


errorList = []
epochs = []
for i in range(100):
    W = np.array([0.0,0.0])
    b = 0.0
    for j in range(epochsValue):
        predictions = X @ W + b         
        errors = Y.flatten() - predictions
        W = W + lr * ((X.T @ errors) / len(Y))
        b = b + lr * np.mean(errors)
    err = calculate_multivariate_error(X, Y, W, b)
    
    errorList.append(err)
    epochs.append(epochsValue)
    epochsValue += 100
elbow = KneeLocator(epochs, errorList, curve="convex", direction="decreasing")
if elbow.knee is None:
    print("No optimal learning rate found.")
else:
    print(f"Optimal learning rate for no.occupants & temp : {elbow.knee} with error: {errorList[np.where(epochs == elbow.knee)[0][0]]}")
axs[1,2].plot(epochs, errorList, color="cyan", label=f"no.occupants & temp \n with learning rate {lr}")

axs[1,2].set_title(f"Error vs Epochs\n for no.occupants & temp")
axs[1,2].set_xlabel("epochs")
axs[1,2].set_ylabel("error")
axs[1,2].legend()

plt.legend()
plt.show()