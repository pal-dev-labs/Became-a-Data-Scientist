% Script for Atlantic Multidecadal Oscillation attribution studies via neural network model.
% In this configuration it has been modified in order to obtain forecasts of
% future scenarios of AMO, using CMIP6 scenarios of radiative forcings.

clear
close all
clc

% Loading data, the excell file contains radiative forcing data for the different
% RCP scenarios (each sheet a different scenario), past years are instead 
% real observations. In particular, on each sheet we have:
% 1: Time (years) 1866-2100
% 2: RFVOL: Radiative forcing of stratospheric sulfates 
% 3: RFSOLAR: Solar Radiative Forcing
% 4: RFANTH: Total anthropogenic forcing Radiative Forcing
% 5: RFWARM: RFGHG+RFBC
% 6: RFCOOL: Sulphates+Gases with cooling RF effect
% 7: AMO: Atlantic Multidecadal Oscillation
% 8: RFSOLAR_LOW: Solar Radiative Forcing in a future low power regime
% 9: RFSOLAR_HIGH: Solar Radiative Forcing in a future high power regime
% 10: RFCOOL_UP: A hypotetical future serie of high concentration sulfates (cooling effect on global mean T)

% Data selection for training of the neural network model
% Choose a different line for a different RCP scenario
% Mdata = xlsread('CMIP6_AMO.xlsx',1,'A8:J163'); %Data 1856-2011 RCP3.0
% Mdata = xlsread('CMIP6_AMO.xlsx',2,'A8:J163'); %Data 1856-2011 RCP4.5
% Mdata = xlsread('CMIP6_AMO.xlsx',3,'A8:J163'); %Data 1856-2011 RCP6.0
Mdata = xlsread('CMIP6_AMO.xlsx',4,'A8:J163'); %Data 1856-2011 RCP8.5

% Data selection for forecast of future scenarios
% MFore = xlsread('CMIP6_AMO.xlsx',1,'A164:J252'); %Data 2012-2100 RCP3.0
% MFore = xlsread('CMIP6_AMO.xlsx',2,'A164:J252'); %Data 2012-2100 RCP4.5
% MFore = xlsread('CMIP6_AMO.xlsx',3,'A164:J252'); %Data 2012-2100 RCP6.0
MFore = xlsread('CMIP6_AMO.xlsx',4,'A164:J252'); %Data 2012-2100 RCP8.5

% Preliminary settings
nval = 15; % Number of elements of validation set (generally, in literature, it is reccomended to use about 10% of the whole dataset)       
EnsNum = 20;  % Number of ensemble Members

vettColIN = [5 10 8 2]; % Input elements position
vettColTG = 7; % Target element(s) position
Ntarget = length(vettColTG);  
Npattern = length(Mdata);     
firstpatt = 1;      
lastpatt = length(Mdata);

% Neural Network parameters specification
vettNeu = [4]; % Number of neurons of hidden layer
max_ep = 5000; % Maximum number of training epochs
min_mse = 0.; % Minimum mse for training
goodperf = 0.40; % Minimum accepted performance. If the training do not obtain
% this condition, than the network is trained again. If never this
% condition is satisfied, than the network with the lower error is
% considered (see below).
learningRate = 0.35;                    
momento = 0.6;                       
                    
%% MATRICES DEFINITION
inputMatr = (Mdata(firstpatt:lastpatt,vettColIN))';
foreMatr = (MFore(1:end,vettColIN))';
NpattFore = length(foreMatr);
targetMatr = (Mdata(firstpatt:lastpatt,vettColTG))';
y = zeros(size(targetMatr));
ynorm = zeros(size(targetMatr)); 

%% MATRIX NORMALIZATION
[targetMatrNorm, targetMatrS] = mapstd(targetMatr); 
IMAT = [inputMatr foreMatr];
inputMatrNorm = mapstd(IMAT); 
proMatrNorm = inputMatrNorm(:,Npattern+1:end);
inputMatrNorm(:,Npattern+1:end) = []; 

%% Neural Network definition
net = feedforwardnet(vettNeu,'trainbfg'); 
net.layers{1}.transferFcn = 'tansig'; 
net.layers{2}.transferFcn = 'purelin';

%% Figure 1 - AMO Future Scenarios all ensemble members
scrsz = get(0,'ScreenSize');
fig1 = figure('Position',[1 scrsz(2) scrsz(3) scrsz(4)]);
plot(Mdata(firstpatt:lastpatt,1),targetMatr(1,1:lastpatt-firstpatt+1),'k-','LineWidth',3); %Grafico del Target
hold on
grid on
axis([1850 2100 -.8 .8])
ylabel('AMO index [K]', 'Fontsize', 13)
xlabel('Time [years]','Fontsize',13)

%% Figure 2 - AMO Future Scenarios ensemble mean
scrsz = get(0,'ScreenSize');
fig2 = figure('Position',[1 scrsz(2) scrsz(3) scrsz(4)]);
plot(Mdata(firstpatt:lastpatt,1),targetMatr(1,1:lastpatt-firstpatt+1),'k','LineWidth',3); %Grafico del Target
hold on
grid on
axis([1850 2100 -.8 .8])
ylabel('AMO index [K]', 'Fontsize', 13)
xlabel('Time [years]','Fontsize',13)

%% Neural Network training and application to forecast AMO
for numensemble = 1:EnsNum 
    
%     NOTE: in this version (for forecast future scenarios) test is calculated
%     just on the last year of dataset, while training e validation are
%     performed on the remaining data.
    for i = Npattern:Npattern 
        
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
        net.trainParam.mc = momento;
        net.trainParam.epochs = max_ep;
        net.trainParam.goal = min_mse;
        net.trainParam.min_grad = 0; 
        
        for k=1:100
            net = init(net);
            [net,tr] = train(net,inputMatrNorm,targetMatrNorm);
            netg{k,:} = net;
            performance(k) = tr.perf(1, tr.best_epoch+1);
            
            if(tr.best_epoch < 100) % If the epochs of convergence is lesser than 100, training is performed again
                continue;
            end
                      
            if(tr.perf(1,tr.best_epoch+1)<=accettabperf) % If performance is lesser than minimum accepted performance
               ynorm(:,i) = sim(net,inputMatrNorm(:,i)); 
               y(:,i) = mapstd('reverse',ynorm(:,i),targetMatrS);
               break;                                 
      
            else
            end       
   
        end
        
%         As said, if the training was not satisfy the above conditions, we
%         however consider the better network .
        if k==100 
            [best, best_IND] = min(performance);
            net = netg{best_IND, :};
            disp('WARNING!! The network with the lower error will be selected!')
            ynorm(:,i) = sim(net, inputMatrNorm(:,i)); 
            y(:,i) = mapstd('reverse', ynorm(:,i), targetMatrS);

        end
        
    end
%     Plot of the ensemble member
    figure(1)
    for tt=1:NpattFore
        yProNorm(tt,numensemble) = sim(net,proMatrNorm(:,tt));
        yPro(tt,numensemble) = mapstd('reverse',yProNorm(tt,numensemble),targetMatrS);
    end
    plot(2012:2100, yPro(:,numensemble),'r-')
    
end

ENSMEAN = mean(yPro,2);
% Plot of the Ensemble Mean
figure(1)
plot(2012:2100, ENSMEAN,'b-','LineWidth',3)
figure(2)
plot(2012:2100, ENSMEAN,'b-','LineWidth',3)

% Save images (NOTE: you have to modify file name and/or path if you want to save images for different runs).
saveas(fig1, 'Future_Scenario.fig','fig');
saveas(fig2, 'Future_Scenario_ENS_MEAN.fig','fig');

% Save data
xlswrite('Scenario_AMO.xls', yPro, 1, 'B2:U83') %All the ensemble members
xlswrite('Scenario_AMO.xls', ENSMEAN, 1, 'V2:V83') %Ensemble mean

