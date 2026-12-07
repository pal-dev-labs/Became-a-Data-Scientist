#!/usr/bin/env python
# coding: utf-8

import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow import keras
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler

'''
% Matrix "dataset" content (data from 1850):
% 1 Time (years) 
% 2 HadCRUT4 Global Mean Temperature Anomalies
% 3 RFGHG: Radiative Forcing anomalies of Greenhouse Gases
% 4 RFBC: Radiative Forcing anomalies of Black Carbon
% 5 RFSOX: Radiative Forcing anomalies of sulfates
% 6 RFSOLAR: Radiative Forcing anomalies of Total Solar Irradiance
% 7 RFVOL: Radiative forcing of stratospheric sulfates (Volcanoes)
% 8 AMO: Atlantic Multidecadal Oscillation (starting from 1866)
% 9 SOI: Southern Oscillation Index (starting from 1866)
% 10 PDO: Pacific Decadal Oscillation (starting from 1866)
% 11 RFANTH: Total anthropogenic radiative forcing (RFGHG + RFBC + RFSOX)
% 12 RFSOLSTAT: Reconstructed Solar Radiative Forcing anomalies on the basis of first 65 values of RFSOLAR serie
% 13 RFSOX CMIP5: Radiative Forcing anomalies of sulfates (CMIP5 dataset)
% 14 RFGHG CMIP5: Radiative Forcing anomalise of Greenhouse Gases (CMIP5 dataset)
% 15 RFBC CMIP5: Radiative Forcing anomalies of Black Carbon (CMIP5 dataset)
% 16 RFWARM CMIP5: RFGHG+RFBC (CMIP5 dataset)
% 17 RFANTH CMIP5: Total anthropogenic radiative forcing by CMIP5 dataset (RFGHG + RFBC + RFSOX) 
% 18 RFSOX Hansen: Radiative Forcing anomalies of sulfates (Hansen dataset)
% 19 RFGHG Hansen: Radiative Forcing anomalise of Greenhouse Gases (Hansen dataset) 
% 20 RFBC Hansen: Radiative Forcing anomalies of Black Carbon (Hansen dataset)
% 21 RFWARM Hansen: RFGHG+RFBC (Hansen dataset)
% 22 RFANTH Hansen: Total anthropogenic radiative forcing by Hansen dataset (RFGHG + RFBC + RFSOX) 
'''

#%%
dataset_raw = pd.read_excel("./Global-mean-T_dataset.xlsx")
data
dataset_raw.info

nval = 15; # Number of elements of validation set (generally, in literature, it is reccomended to use about 10% of the whole dataset)
EnsNum = 20;  # Number of ensemble members

# extract 4 predictors and target (lnEMjit)
dataset = dataset_raw[['RFANTH','RFSOLAR','RFVOL','AMO','RFGHG CMIP5', 'HADCRUT4']]

# check null data
print(dataset.isnull().sum())

# remove null data
dataset.dropna(inplace=True)

# recheck null data
print(dataset.isnull().sum())

targetMatr = dataset['HADCRUT4']  # Target data
inputMatr = dataset[['RFANTH','RFSOLAR','RFVOL','AMO']] # Predictors data
inputMatrATTR = dataset[['RFANTH','RFGHG CMIP5','RFVOL','AMO']]

Ntarget = 1; # Number of target
Npattern = len(dataset); # Length of dataset


matrensemble1 = np.zeros((Ntarget,Npattern,EnsNum)); # Basic test
matrensemble2 = np.zeros((Ntarget,Npattern,EnsNum)); # RFANTH at levels of 1850 - used during test of neural network
matrensemble3 = np.zeros((Ntarget,Npattern,EnsNum)); # RFSOLSTAT - used during test of neural network
matrensemble4 = np.zeros((Ntarget,Npattern,EnsNum)); # RFVOL=1 - used during test of neural network


y = np.zeros((Npattern));
ySENS2 = np.zeros((Npattern));
ySENS3 = np.zeros((Npattern));
ySENS4 = np.zeros((Npattern));

ynorm = np.zeros((Npattern));
ynormSENS2 = np.zeros((Npattern)); 
ynormSENS3 = np.zeros((Npattern));
ynormSENS4 = np.zeros((Npattern));

#%%
# MATRIX NORMALIZATION

# The equivalent function of mapminmax in Python is MinMaxScaler from the scikit-learn library.
#MinMaxScaler normalize data by scaling the minimum and maximum values of each feature to 
#a specified range, typically [-1, 1]. This helps to ensure that the inputs and targets have a similar magnitude,
#which can improve the performance of the neural network.

# Create the scaler
scaler = MinMaxScaler(feature_range=(-1, 1))

# Normalize the input data
inputMatrNorm = scaler.fit_transform(inputMatr) # Used for training

# Normalize the target data
target1 = targetMatr.values
target1 = target1.reshape(target1.shape[0], 1)
targetMatrNorm = scaler.fit_transform(target1)

inputMatrNorm_TEST2 = scaler.fit_transform(inputMatr); # Used for test - RFANTH at levels of 1850

inputMatrNorm_TEST3 = scaler.fit_transform(inputMatrATTR); # Used for TEST - RFSOLSTAT

inputMatrNorm_TEST4 = scaler.fit_transform(inputMatr); # Used for TEST - RFVOL=1

# Fix values for attribution test  
# Used for TEST - RFANTH kept constant at levels of 1850
inputMatrNorm_TEST2[:,0]=inputMatrNorm_TEST2[0,0]

# Used for TEST - RFSOLSTAT
max2 = inputMatrATTR['RFGHG CMIP5'].values[0:64].max()
indMax = np.argmax(inputMatrATTR['RFGHG CMIP5'].values[0:64])
min2 = inputMatrATTR['RFGHG CMIP5'].values[0:64].min()
indMin = np.argmin(inputMatrATTR['RFGHG CMIP5'].values[0:64])


for k = 1:length(colDiff)

    
    estSup = inputMatrNorm(colDiff(k),indMax);
    estInf = inputMatrNorm(colDiff(k),indMin);
    inputMatrNorm_TEST3(colDiff(k),:) = mapminmax (inputMatrATTR(colDiff(k),:), estInf, estSup); 
end

# Used for TEST - RFVOL=1
inputMatrNorm_TEST4[:,2] = 1;

# fino a qui.                    
                
# Number of elements of validation set (generally, in literature, it is reccomended to use about 10% of the whole dataset)
nval = round(Npattern/10); 



# Normalize the target data
target1 = targetMatr.values
target1 = target1.reshape(target1.shape[0], 1)
targetMatrNorm = scaler.fit_transform(target1)

# Hyperparameters
# Neural Network parameters specification
EnsNum = 20;  # Number of ensemble members
neurons = 4; # Number of neurons of hidden layer
epochs1 = 100 # number of epochs
#max_ep = 5000; # Maximum number of training epochs
#min_mse = 0.; # Minimum mse for training
#goodperf = 0.160; # Minimum accepted performance
#learningRate = 0.35;                    
#momento = 0.6;          

#%%
#Npattern = 5
EnsNum = 20
Npattern = len(targetMatr)
#EnsNum = 20

mseStoreEns = np.zeros((Npattern,EnsNum))
yStoreEns = np.zeros((Npattern,EnsNum))
yLinEns= np.zeros((Npattern,EnsNum))
mseLinEns = np.zeros((Npattern,EnsNum))

# Define the NN Model
model = keras.Sequential([ 
keras.layers.Dense(units=neurons, activation='tanh', input_shape=(4,)),
keras.layers.Dense(units=1)])
# Compile the model
model.compile(loss='mse', optimizer='adam')

for numensemble in range(0,EnsNum):
    
    y_pred = np.zeros(Npattern)
    mse = np.zeros(Npattern)
    y_pred_lin = np.zeros(Npattern)
    mseLin = np.zeros(Npattern)

    for testInd in range(0,Npattern):

        # test sample
        print('TestInd:',testInd, 'Ensemble:', numensemble)
        testInput = inputMatrNorm[testInd,:]
        testInput = testInput.reshape(1,4)

        testTarget = targetMatrNorm[testInd,:].reshape(-1,1)

        a = np.delete(inputMatrNorm, testInd, axis=0)
        b = np.delete(targetMatrNorm, testInd, axis=0)
        
        X_train, X_test, y_train, y_test = train_test_split(a, b, test_size=0.1)

        # Train the model on the training set
        model.fit(X_train, y_train, epochs=epochs1, verbose=0);

        ## Make the predictions with NN
        y_pred_norm = model.predict(testInput)
        y_pred[testInd]=  scaler.inverse_transform(y_pred_norm)

        # Evaluate the NN model
        mse[testInd] = tf.keras.metrics.mean_squared_error(scaler.inverse_transform(testTarget), y_pred[testInd]).numpy()

        # Linear Regression
        modelLin = LinearRegression()
        modelLin.fit(X_train, y_train)
        y_pln = modelLin.predict(testInput)
        y_pred_lin[testInd] = scaler.inverse_transform(y_pln)
        mseLin[testInd] = np.mean((y_pred_lin[testInd] - scaler.inverse_transform(testTarget))**2)

    yStoreEns[:,numensemble] = y_pred
    mseStoreEns[:,numensemble] = mse
    yLinEns[:,numensemble]= y_pred_lin
    mseLinEns[:,numensemble] = mseLin

#%%

np.savetxt('yStoreEns.csv', yStoreEns, delimiter=',')
np.savetxt('mseStoreEns.csv', mseStoreEns, delimiter=',')
np.savetxt('yLinEns.csv', yLinEns, delimiter=',')
np.savetxt('mseLinEns.csv', mseLinEns, delimiter=',')

#%%
plt.figure(figsize=(10, 6))
for i in range(0,Npattern):
    plt.plot(yStoreEns[:,i])
#plt.plot(targetMatr.values)
#plt.plot(yLinStore)
#plt.plot(yStoreEns[:,1])
#plt.plot(targetMatr.values)
#plt.plot(yStoreEns[:,2])
#plt.plot(yStoreEns[:,0])
#plt.plot(mseLinEns[:,0])


plt.plot(inputMatr['years'], targetMatr)

inputMatr

