% Script for global mean temperature attribution studies via neural network model.
% In this configuration it works using RFANTH, RFSOLAR, RFVOL as predictors
% to reconstruct global mean temperature. Furthermore, attribution is performed in   
% test phase of neural network with three different configurations:
% - RFANTH kept constant at 1850 value;
% - RFSOLSTAT 'low regime' solar activity
% - RFVOL = 1

clear
close all
clc

dataset = xlsread('dataset.xlsx','Foglio2');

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

%% PRELIMINARY SETTINGS
nval = 15; % Number of elements of validation set (generally, in literature, it is reccomended to use about 10% of the whole dataset)
EnsNum = 20;  % Number of ensemble members
         
vettColIN = [11 6 7 8]; % Input elements position
vettColInAT = [11 14 7 8]; % Input elements position to use in attribution test
colDiff = find(vettColIN~=vettColInAT);
vettColTG = 2; % Target element(s) position
Ntarget = length(vettColTG); % Number of target
Npattern = length(dataset); % Length of dataset

% Neural Network parameters specification
neurons = 4; % Number of neurons of hidden layer
max_ep = 5000; % Maximum number of training epochs
min_mse = 0.; % Minimum mse for training
goodperf = 0.160; % Minimum accepted performance
learningRate = 0.35;                    
momentum = 0.6;                               

%% MATRICES DEFINITION
inputMatr = (dataset(:,vettColIN))';
inputMatrATTR = (dataset(:,vettColInAT))';
targetMatr = (dataset(:,vettColTG))'; 

matrensemble1 = zeros(Ntarget,Npattern,EnsNum); % Basic test
matrensemble2 = zeros(Ntarget,Npattern,EnsNum); % RFANTH at levels of 1850 - used during test of neural network
matrensemble3 = zeros(Ntarget,Npattern,EnsNum); % RFSOLSTAT - used during test of neural network
matrensemble4 = zeros(Ntarget,Npattern,EnsNum); % RFVOL=1 - used during test of neural network

y = zeros(size(targetMatr));
ySENS2 = zeros(size(targetMatr));
ySENS3 = zeros(size(targetMatr));
ySENS4 = zeros(size(targetMatr));

ynorm = zeros(size(targetMatr));
ynormSENS2 = zeros(size(targetMatr)); 
ynormSENS3 = zeros(size(targetMatr));
ynormSENS4 = zeros(size(targetMatr));

%% MATRIX NORMALIZATION
inputMatrNorm = mapminmax(inputMatr); % Used for training
[targetMatrNorm,targetMatrS] = mapminmax(targetMatr);

inputMatrNorm_TEST2 = mapminmax(inputMatr); % Used for test - RFANTH at levels of 1850

inputMatrNorm_TEST3 = mapminmax(inputMatrATTR); % Used for TEST - RFSOLSTAT

inputMatrNorm_TEST4 = mapminmax(inputMatr); % Used for TEST - RFVOL=1


%% Fix values for attribution test  
% Used for TEST - RFANTH kept constant at levels of 1850
for i = 1:Npattern
    index = find(vettColIN==11);
    inputMatrNorm_TEST2(index,i) = inputMatrNorm_TEST2(index,1);
end

% Used for TEST - RFSOLSTAT
for k = 1:length(colDiff)
    [max2, indMax] = max(inputMatrATTR(colDiff(k),1:65));
    [min2, indMin] = min(inputMatrATTR(colDiff(k),1:65));
    
    estSup = inputMatrNorm(colDiff(k),indMax);
    estInf = inputMatrNorm(colDiff(k),indMin);
    inputMatrNorm_TEST3(colDiff(k),:) = mapminmax (inputMatrATTR(colDiff(k),:), estInf, estSup); 
end

% Used for TEST - RFVOL=1
ColNatCost = find(vettColIN==7);
for i=1:Npattern
    inputMatrNorm_TEST4(ColNatCost,i) = 1;
end

%% Nural network
net = newff(inputMatrNorm,targetMatrNorm,neurons, {'tansig' 'purelin'}, 'traingdm'); 

%% Figure 1 - Reconstruction of the dataset
scrsz = get(0,'ScreenSize');
fig1 = figure('Position',[1 scrsz(2) scrsz(3) scrsz(4)]);
plot(dataset(:,1),targetMatr(1,:),'k','LineWidth',3); 
hold on
grid on
title('Predictors: RFANTH - RFSOLAR - RFVOL','Fontsize',16)
ylabel('Temperature anomalies [K]')
xlabel('Time [Years]')

%% Figure 2 - Attribution: RFANTH at levels of 1850
scrsz = get(0,'ScreenSize');
fig2 = figure('Position',[1 scrsz(2) scrsz(3) scrsz(4)]);
plot(dataset(:,1),targetMatr(1,:),'k','LineWidth',3); 
hold on
grid on
title('Attribution: RFANTH const','Fontsize',16)
ylabel('Temperature anomalies [K]')
xlabel('Time [Years]')

%% Figure 3 - Attribution: RFSOLSTAT
scrsz = get(0,'ScreenSize');
fig3 = figure('Position',[1 scrsz(2) scrsz(3) scrsz(4)]);
plot(dataset(:,1),targetMatr(1,:),'k','LineWidth',3); 
hold on
grid on
title('Attribution: RFSOLSTAT const','Fontsize',16)
ylabel('Temperature anomalies [K]')
xlabel('Time [Years]')

%% Figure 4 - Attribution: RFVOL=1
scrsz = get(0,'ScreenSize');
fig4 = figure('Position',[1 scrsz(2) scrsz(3) scrsz(4)]);
plot(dataset(:,1),targetMatr(1,:),'k','LineWidth',3);
hold on
grid on
title('Attribution: RFVOL=1','Fontsize',16)
ylabel('Temperature anomalies [K]')
xlabel('Time [Years]')

%% NEURAL NETWORK TRAINING-VALIDATION-TEST
for numensemble = 1:EnsNum 
    
    for i=1:Npattern 
        
        if(i==1)
            TrValIND = (2:Npattern);
        elseif(i==Npattern)
            TrValIND = (1:Npattern-1);
        else
            TrValIND = [(1:i-1) (i+1:Npattern)];
        end
        
        [trainIND, valIND] = ValTrainDiv(TrValIND,nval); 

        net.divideFcn = 'divideind';
        net.divideParam.trainInd = trainIND;
        net.divideParam.valInd = valIND;
        net.divideParam.testInd = i;
        
        net.performFcn = 'mse'; 
        net.trainParam.lr = learningRate; 
        net.trainParam.showWindow=0;
        net.trainParam.show = 25;
        net.trainParam.max_fail = 20;
        net.trainParam.mc = momentum;
        net.trainParam.epochs = max_ep;
        net.trainParam.goal = min_mse;
        net.trainParam.min_grad = 0; 
        contat=1;
        
        for k=1:100
           net = init(net);
           [net,tr] = train(net,inputMatrNorm,targetMatrNorm);
   
           if(tr.best_epoch < 100) % If the epochs of convergence is lesser than 100, training is performed again
               continue;
           end
           
           if(tr.perf(1,tr.best_epoch+1)<=goodperf) % If performance is lesser than minimum accepted performance
               
               % Basic Test
               ynorm(:,i) = sim(net,inputMatrNorm(:,i)); 
               y(:,i) = mapminmax('reverse',ynorm(:,i),targetMatrS);
               
               % Attribution: RFANTH at levels of 1850
               ynormSENS2(:,i) = sim(net,inputMatrNorm_TEST2(:,i));
               ySENS2(:,i) = mapminmax('reverse',ynormSENS2(:,i),targetMatrS);
               
               % Attribution: RFSOLSTAT
               ynormSENS3(:,i) = sim(net,inputMatrNorm_TEST3(:,i));
               ySENS3(:,i) = mapminmax('reverse',ynormSENS3(:,i),targetMatrS);
               
               % Attribution: RFVOL=1
               ynormSENS4(:,i) = sim(net,inputMatrNorm_TEST4(:,i));
               ySENS4(:,i) = mapminmax('reverse',ynormSENS4(:,i),targetMatrS);
               
               break;                                 
                                        
           else
               
           end                                        
   
        end
    end
    
    % Plot of ensemble members
    figure(1)
    plot(dataset(:,1),y(1,:),'r');
    matrensemble1(:,:,numensemble)=y;
        
    figure(2)
    plot(dataset(:,1),ySENS2(1,:),'r');
    matrensemble2(:,:,numensemble)=ySENS2;
    
    figure(3)
    plot(dataset(:,1),ySENS3(1,:),'r');
    matrensemble3(:,:,numensemble)=ySENS3;
        
    figure(4)
    plot(dataset(:,1),ySENS4(1,:),'r');
    matrensemble4(:,:,numensemble)=ySENS4;
    
end

ENS_MEAN = mean(matrensemble1,3);
ENS_MEAN_SENS2 = mean(matrensemble2,3);
ENS_MEAN_SENS3 = mean(matrensemble3,3);
ENS_MEAN_SENS4 = mean(matrensemble4,3);
matrensemble1(1,:,21) = ENS_MEAN;
matrensemble2(1,:,21) = ENS_MEAN_SENS2;
matrensemble3(1,:,21) = ENS_MEAN_SENS3;
matrensemble4(1,:,21) = ENS_MEAN_SENS4;

% Plot of the ensemble mean
figure(1)
plot(dataset(:,1),ENS_MEAN,'b','LineWidth',3)
figure(2)
plot(dataset(:,1),ENS_MEAN_SENS2,'b','LineWidth',3)
figure(3)
plot(dataset(:,1),ENS_MEAN_SENS3,'b','LineWidth',3)
figure(4)
plot(dataset(:,1),ENS_MEAN_SENS4,'b','LineWidth',3)

% Save data
xlswrite('Neural_network_simulations.xlsx',squeeze(matrensemble1),1,'C2:W163')
xlswrite('Neural_network_simulations.xlsx',squeeze(matrensemble2),2,'C2:W163')
xlswrite('Neural_network_simulations.xlsx',squeeze(matrensemble3),3,'C2:W163')
xlswrite('Neural_network_simulations.xlsx',squeeze(matrensemble4),4,'C2:W163')

% Save images
saveas(fig1, 'Predictors_RFANTH_RFSOLAR_RFVOL.fig','fig');
saveas(fig2, 'Attribution_RFANTH_1850.fig','fig');
saveas(fig3, 'Attribution_RFSOLSTAT.fig','fig');
saveas(fig4, 'Attribution_RFVOL1.fig','fig');
