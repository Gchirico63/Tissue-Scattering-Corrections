# -*- coding: utf-8 -*-
"""
Created on Mon Mar 28 10:23:27 2022

@author: Molly A. May
"""

# F-sharp
"""
Created on Fri Jul 31 16:33:42 2020
This file simulates the basic working principle of DASH
A random phase scatterer is assumed, which is optically in the same plane ("conjugate") as the correction device (SLM)
Just execute this Python file. 
If desired, some parameters can be changed in the section below "user parameters"
@author: q004aj
"""

#importing required packages
from numpy import * 
from matplotlib.pyplot import *
import random
import pandas as pd
import matplotlib.gridspec as gridspec 

#%% user parameters

# method = "F-SHARP"  #choose either "DASH" or "F-SHARP"
method = "DASH"

NN = 16 ## 16 #side length of the SLM in pixels; the number of correctable modes is thus N x N
N = 32 #number of scattered modes = N^2   INVERTED !!!!!

iter = 8 #no. of iterations, i.e. full mode cycles

eta = 400 #efficiency of 2-photon signal generation; vary e.g. between 1 and 100

sampletype = 'bead'  #sample can be a point source: "bead" or a 2D fluorescent plane: "layer"

trials = 1 #run multiple trials to find standard deviation
all_data = zeros([NN**2*iter, trials])
    
#%% calculating plane-wave modes / definition of required functions

N_modes = NN*NN   ###this is the original
M = np.zeros((N, N, N_modes)) #initializing array of modes
k = fft.fftfreq(NN, 1/NN)
Kx, Ky = np.meshgrid(k,k) #pixel coordinates
print (Kx.max())
mm = 0
for m in range(NN):      
    for n in range(NN):            
        gx = -pi + (n+1)*2*pi/NN #grating vector in x
        gy = -pi + (m+1)*2*pi/NN #grating vector in x
        M[:,:,mm] = np.resize((gx*Kx + gy*Ky), (N,N))
        mm += 1

        

######################################################################
def TPEF(E_in, scat, sample): #two photon fluorescence signal
    "calculation of two photon signal based on pupil field"
    I2ph = int(eta*1e3*sum(np.abs(sample * (np.fft.fft2(scat * E_in)/N/N))**4))
    return np.random.poisson(I2ph)
#################################################################à
def Plot_results(eta,sample,scat,E_in,a,C):
    N = E_in.shape[0]
   
    Imm_2ph_c = eta*1e3*np.abs(sample * (np.fft.fft2(scat * E_in * exp(1j*angle(C)) ))/N/N)**4
    Imm_2ph   = eta*1e3*np.abs(sample * (np.fft.fft2(scat * E_in                    ))/N/N)**4
   
    print ('max original intensity =',Imm_2ph.max(),' ; sum:',Imm_2ph.sum())
    print ('maxcorr=',Imm_2ph_c.max(),' ; sum:',Imm_2ph_c.sum())
   
    Fig,ax = subplots(2,2)
    i0= ax[0,0].imshow((Imm_2ph),cmap='hot')
    ax[0,0].axis('off')
    ax[0,0].set_title('Int)')
    colorbar(i0,ax=ax[0,0],fraction=0.046, pad=0.04)
    i1=ax[0,1].imshow((Imm_2ph_c),cmap='hot')
    ax[0,1].axis('off')
    ax[0,1].set_title('(Int_corr)')
    colorbar(i1,ax=ax[0,1],fraction=0.046, pad=0.04)
    
    i2=ax[1,0].imshow(angle(C))
    ax[1,0].axis('off')
    ax[1,0].set_title(' Correction Angle')
    colorbar(i2,ax=ax[1,0],fraction=0.046, pad=0.04)

#    i3=ax[1,1].imshow(angle(scat))
    i3=ax[1,1].plot(np.abs(a))
    ax[1,1].axis('on')
    ax[1,1].set_title(' amplitudes')
    ax_right = ax[1,1].twinx()
    ax_right.plot(np.angle(a), 's-', color='red')  # Using 's-' for a different marker
    ax_right.set_ylabel("Angle (radians)")
#    colorbar(i2,ax=ax[1,1],fraction=0.046, pad=0.04)

    show()
    return 0
##########################################################
def Mask_Gauss(N,N0):
    N2 = int(N/2)
    maschera = np.zeros((N,N))

    for i in range(N):
        for j in range(N):
            if ((i-N2)**2 + (j-N2)**2) < N0**2:
                maschera[i,j] = 1
    print ("mask:",N,N0)
    return (maschera)
###########################################################
def Gauss_int(N,N0):
    N2 = int(N/2)
    E_g = np.zeros((N,N))

    for i in range(N):
        for j in range(N):
            E_g[i,j] = np.exp(-((i-N2)**2 + (j-N2)**2)/N0**2)
    return E_g

#%% EXECUTE OPTIMIZATION
### first a check of the effect

maxScat         = 1 ### maximum effect of scattering
########## generalize the number of thetao
N_thetap        = 11
"""
### first visualize the effect of scattering
BB = np.abs(sample * (np.fft.fft2(scat * E_in)/N/N))**4
scat = np.exp(1j*2*pi*maxScat*np.random.rand(N,N)) #create a random phase scatterer
imshow(BB.real);colorbar()
"""
### we have visualized the original effect

for idx in range(trials):     ##########à these are to compute the std
    
    scat = np.exp(1j*2*pi*maxScat*np.random.rand(N,N)) #create a random phase scatterer
    theta   = np.zeros(N_thetap)

    for ktp in range(N_thetap):
        theta[ktp] = ktp * 2*np.pi/float(N_thetap)
#    theta = array([0, 2*pi/3, 4*pi/3]) #reference phase values
    ####èprepare list to save 
    GranIph         = np.zeros((N_modes,N_thetap))

    f = 0.3 #energy fraction going into the testing M
    
    #initializations
    E_in = ones((N,N), dtype="complex")
    
    I2ph = zeros((N_thetap))
    a = zeros(N_modes, dtype = "complex") #initializing mode correction amplitudes
    C = zeros((N,N), dtype = "complex") #initializing correction mask
    signals = zeros((iter, N_modes))
    
    if sampletype == 'layer':
        sample = np.ones((N,N)) #fluorescent plane
    elif sampletype == 'bead':
        sample = zeros((N,N));
        N0 = 4
        sample = Mask_Gauss(N,N0);   #single beacon
   
    for i in range(iter):
                
        for m in range(N_modes): #mode-stepping loop
             
            for p in range(size(theta)): #phase-stepping loop
                           
                if method == "F-SHARP":
                    E_SLM = sqrt(f) * exp(1j*M[:,:,m] + 1j*theta[p]) + sqrt(1-f) * exp(1j*angle(C))   #F-SHARP overlaps two "real" beams 
                elif method == "DASH":
                    E_SLM = exp(1j * angle(sqrt(f) * exp(1j*M[:,:,m] + 1j*theta[p]) + sqrt(1-f) * exp(1j*angle(C)))) #in DASH, the two beams are created by a single phase-only SLM
                
                I2ph[p] = TPEF(E_SLM, scat, sample) #get 2-photon signal
                GranIph[m,p] = I2ph[p]   
            signals[i, m] = np.mean(I2ph) #mean signal over all phase steps
            a[m] = np.sum(sqrt(I2ph) * exp(+1j*theta)) / size(theta) #retrieving a = |a|*exp(1j*phi_m), we multiply with exp(+1j*theta) instead of exp(-1j*theta), because we want to directly calculate the correction phase )
            #####  recheck what is the effect of the correction on the SAME mode
                
            if method == "DASH":
                C += a[m] * exp(1j*M[:,:,m]) #for DASH, immediately update the correction mask
        
        print('iteration=',iter-i,round(signals[i,:].mean(),2))
        #Plot_results(eta,sample,scat,E_in,C)
        if method == "F-SHARP":
            C = np.sum(a * exp(1j * M), 2) #for F-SHARP, a correction pattern is calculated after every full mode iteration
    all_data[:,idx] = ravel(signals)

#-------------- display results------------------
N_disp_modes = 5
F1,A1       = subplots(N_disp_modes,N_disp_modes) 
for ax in A1.flatten():
    ax.set_xticks([])
    ax.set_yticks([])
    
i0          = 0
i1          = i0 + N_disp_modes**2

for kit in range(i0,i1):
    rr  = int(kit // N_disp_modes)
    cc  = int(kit - N_disp_modes*rr)
    A1[rr,cc].plot(theta,GranIph[kit,:],'o-',markersize=4)
   
    A1[rr, cc].set_title(f"{kit}; {round(np.angle(a[kit]),2)}",size=6)

    print( np.argmax( GranIph[kit,:]),  theta[np.argmax( GranIph[kit,:]) ]  )

#A1[1].plot(theta[np.argmax(Mdata[1:,:],axis=1)])
show()

#display singal trend
figure(1)        
plot(mean(all_data, axis = 1))
xlabel('measurement no.')
#label('2 photon signal / photons')
grid(1)        
title(method + ", " + str(N_modes) + " modes")
show()
print ('I am done')
#display focus
# =============================================================================
# I_scat = np.abs(fft.ifftshift(fft.fft2(scat)))**2
# I_corr = np.abs(fft.ifftshift(fft.fft2(scat * exp(1j*angle(C)))))**2
# 
# figure(2)
# imshow(I_scat, cmap = "jet")
# title("scattered focus irradiance")
# colorbar()
# 
# figure(3)
# imshow(I_corr, cmap = "jet")
# title("corrected focus irradiance")
# colorbar()
# =============================================================================

print("minimum / maximum signals per measurement: " + str(int(np.min(signals))) + " / " + str(int(np.max(signals))) + " photons")

############## plot
Plot_results(eta,sample,scat,E_in,a,C)

