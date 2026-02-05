# -*- coding: utf-8 -*-
"""
Created on Fri Feb 17 17:59:25 2023

@author: G
"""


import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as cols
import math as mt
import matplotlib.gridspec as gridspec
from scipy import misc
import cmath as cm
from PIL import Image, ImageFilter
import os
import pandas as pd
from scipy import optimize as opt


os.chdir("C:\\Users\\G\\Downloads")
os.getcwd()  
###################### fitting ##################
def twoD_Gaussian(xy, amplitude, xo, yo, sigma_x, sigma_y, theta, offset):
    x, y = xy
    xo = float(xo)
    yo = float(yo)    
    a = (np.cos(theta)**2)/(2*sigma_x**2) + (np.sin(theta)**2)/(2*sigma_y**2)
    b = -(np.sin(2*theta))/(4*sigma_x**2) + (np.sin(2*theta))/(4*sigma_y**2)
    c = (np.sin(theta)**2)/(2*sigma_x**2) + (np.cos(theta)**2)/(2*sigma_y**2)
    g = offset + amplitude*np.exp( - (a*((x-xo)**2) + 2*b*(x-xo)*(y-yo) 
                            + c*((y-yo)**2)))
    return g.ravel()
################################################################

def FitWithGauss(xx,yy,initial_guess,Am):
    data_noisy = Am.ravel()
    popt, pcov = opt.curve_fit(twoD_Gaussian, (xx, yy), data_noisy, p0=initial_guess)

    data_fitted = twoD_Gaussian((xx, yy), *popt)

    data_res = (data_fitted - data_noisy)/data_noisy.mean()
    res0 = np.sqrt((data_res**2).mean())
    return popt, res0

#######################################################################
def MakeLens(xx,yy,foc,k0,radius):
    
    N = xx.shape[0]
    rr = xx*xx + yy*yy
    Lens = np.exp(+1j * k0 * rr / (2*foc))
    
    pupil = CircleMask(xx,yy,radius)
    Lens = Lens * pupil
    
    return Lens
################## this is the routine to compute the phase mask
####         with a pure parabolic approximation
#####   x is the radial position

def Phase_sag(xx,yy,RI,foc,k0,radius):
    """
    n = index of refraction
    T : plane at which we compute the phase, should be the thickness
    R : curvature radius 
    radius : half of the size of the lens
    """
    rr = xx*xx + yy*yy
    R = (RI-1)*foc
#    z0 = rr/(2*R)
    z0 = np.sqrt(rr+foc**2) - foc
#    alpha = np.arctan(np.sqrt(rr)/(R-z0))
    alpha = np.arctan2(np.sqrt(rr),(R-z0))

    beta = np.arcsin(np.sin(alpha)/RI)
    cab = np.cos(alpha-beta)    
#    phase = k0*(n*T*(1-1/cab) - z0*(1-n/cab))
    phase = k0*z0*(RI/cab-1)
    
    pupil = CircleMask(xx,yy,radius)
    
    Lens = np.exp(+1j * phase)
    Lens = Lens * pupil
    
    return Lens
#################################   this is simply the phase 
def ParabolicLens(xx,yy,foc,k0,radius,myflag):
    npix = xx.shape[0]
    SagMat = np.zeros((npix,npix))
    rr = xx*xx + yy*yy
    pupil = CircleMask(xx,yy,radius)
    if (myflag==0):
        print ('computing the parabolic lens with Capasso model')
        SagMat = np.exp(1j * k0*((np.sqrt(rr+foc**2) - foc) ))
    elif (myflag == 1):
        print ('computing the parabolic lens with my model')
        SagMat = np.exp(1j * k0*((np.sqrt(rr+foc**2) - foc) * np.sqrt(1+rr/foc**2)))
    
    return SagMat*pupil

##########################################################
def StepPropagation(Ez0,freq,unni,freq0,k0,z):
    
############ propagate 2 
    npix = Ez0.shape[0]
    GB_FT = np.fft.fft2(Ez0)
    #z = 1* z0
#FFy, FFx = np.mgrid[slice(fmin,fmax,df),slice(fmin,fmax,df)]
    FFy = np.outer(unni,freq)
    FFx = np.outer(freq,unni)

    PP = Propagator(k0,FFx,FFy,freq0,z)
    Ez = PP*GB_FT
    Ez = np.fft.ifft2(Ez)
#    Ezm = np.sqrt(Ez*np.conj(Ez))

    return Ez

def GaussianBeam(xx,yy,z,k0,w0,z0):
    
    N = xx.shape[0]
    rr = xx*xx + yy*yy
    
    GausB = np.zeros((N,N),dtype='complex')
    
    GausB = np.exp(-1j*k0*z)*z0/(z0-1j*z)*np.exp(-k0*rr*0.5/(z0-1j*z))
    return GausB

def CircleMask(FFx,FFy,freq0):
    Mask = np.ones((FFx.shape))
    N = FFx.shape[0]
    f2 = freq0**2
    rr = FFx**2 + FFy**2
    for ii in range(N):
        for jj in range(N):
            if (rr[ii,jj]>f2):
                Mask[ii,jj] = 0
    return Mask

def Propagator(k0,FFx,FFy,freq0,z):
    Mask = CircleMask(FFx,FFy,freq0)
    Uni = np.ones((FFx.shape)) * k0*k0
    P = np.zeros((FFx.shape), dtype = 'complex')
#    print (P.shape)
    rr = FFx**2 + FFy**2
    N = FFx.shape[0]
    for ii in range (N):
        for jj in range(N):
            if Mask[ii,jj] == 1:
                P[ii,jj] = np.exp(-1j*z*np.sqrt( Uni[ii,jj] -4*np.pi*np.pi*rr[ii,jj] ))
    return P
 

    
def waist(z,w0,z0):
    return w0*np.sqrt(1+z**2 / z0**2)

def Fitwaist(z,zin,w0,z0):
    return w0*np.sqrt(1+(z-zin)**2 / z0**2)

def Momenta(xx,yy,GB):
    N = GB.shape[0]
    xm2=0
    ym2=0
    xm0 = GB.sum()
    for i in range(N):
        for j in range(N):
            xm2 = xm2 + GB[i,j] * xx[i,j]**2
            ym2 = ym2 + GB[i,j] * yy[i,j]**2
    return xm2/xm0, ym2/xm0           
            
##############################################################    
lam = 0.8 # um
k0 = 2*np.pi/lam
freq0 = 1/lam
w0 = 4 # um
z0 = np.pi * w0**2 / lam

FOV = 300 # 40*w0
npix = 1024
npix2 = int(npix/2)

dx = 2*FOV / float(npix)
xScale = 2*FOV/float(npix)
yy, xx = np.mgrid[slice(-FOV,+FOV,dx), 
                  slice(-FOV,+FOV,dx)]   ### this is an 2D matrix

#zin = -100.0 ## initial position of the beam in um
zin =  +300.0 ## +300 initial position of the beam in um
zin = float(input('currently propagating at '+str(zin)+' um: please modify: '))
niter = 10

#zpos =np.zeros((niter+2))
data = np.zeros((2+niter,3))

WaveFronts =np.zeros((npix,npix,niter+2),dtype='complex')
WaveFit =np.zeros((npix,npix,niter+2),dtype='complex')

#zpos[0] = zin

GB = GaussianBeam(xx,yy,zin,k0,w0,z0)##############ATTTTTTTTTTTTTTTT
WaveFronts[:,:,0] = GB

plt.figure()
plt.imshow(GB.real)
plt.colorbar()

GBm = GB*np.conj(GB)
GBm = np.sqrt(GBm)
#mom= Momenta(xx,yy,GBm.real)

data[0,0] = zin # zpos[0]
#data[0,1] = np.sqrt(round(mom[0],1))
##### fit Gauss 
initial_guess = (0.5,0,0,2.6,2.6,0,0.1)
dNfit = 100 ## fit the wavefront only on a dNfitxdNfit center of the image

popt, res0 = FitWithGauss(xx,yy,initial_guess,GBm.real)
dataFit = twoD_Gaussian((xx, yy), *popt)
WaveFit[:,:,0] = np.reshape(dataFit,(npix,npix))
#factor = 2*np.sqrt(2*np.log(2))
wfit = (popt[3]*dx +popt[4]*dx)/2
data[0,1] = wfit
data[0,2] = res0
print ('moment at zin=',zin,wfit,res0)
initial_guess = popt

###############  NOW PUT THE LENS 
dz = float(input('dz/z0 --- ? '))
Sp = 0 # position of the image or the focus 

MyFlag = 0 # if  0 --> normal; if  1--> addition of my term
flagL = input('Lens ? [0=no]')

if (float(flagL) != 0):
    foc = float(flagL)
    radius = 132 # 1.45*FOV # um
    print ('adding a lens with focal = ',foc,' and radius = ',radius,' um',radius/FOV)
    XX = zin-foc
    XXp = foc**2 * XX /(XX**2 + z0**2)
    Sp = XXp +foc
    print ('focusing at:',Sp)
#    LENS =  MakeLens(xx,yy,foc,k0,radius) ################ ATTENZIONE DA CAMBIARE
    RI = 1.5
    Thick = 50 # um
#    R =  (RI-1)*foc
    LENS = ParabolicLens(xx,yy,foc,k0,radius,MyFlag)
#    LENS = Phase_sag(xx,yy,RI,foc,k0,radius)
    GB = GB*LENS
    
GB_FT = np.fft.fft2(GB)
freq = np.fft.fftfreq(npix,dx)
unni = np.ones(freq.size)


df=freq[1]-freq[0]
fmin = freq.min()
fmax = freq.max()
############ propagate first time at a distance close to the interesting plane
print ('now computing the first plane and then iterating',niter,' times')
z = max(Sp-niter*0.5*dz*z0,0)
print('suggested z_in :',z, Sp)
z = float(input('please input the initial z?'))
ztot = zin + z   
#zpos[1] = ztot

#FFy, FFx = np.mgrid[slice(fmin,fmax,df),slice(fmin,fmax,df)]
FFy = np.outer(unni,freq)
FFx = np.outer(freq,unni)

PP = Propagator(k0,FFx,FFy,freq0,z)
Ez = PP*GB_FT
Ez = np.fft.ifft2(Ez)
Ezm = np.sqrt(Ez*np.conj(Ez))
WaveFronts[:,:,1] = Ez

plt.figure()
plt.imshow(Ezm.real)

plt.figure()
y1 = Ezm.real[int(npix/2),:]/Ezm.real[int(npix/2),:].max()
y2 = GBm.real[int(npix/2),:]/GBm.real[int(npix/2),:].max()
plt.plot(xx[int(npix/2),:],y1,xx[int(npix/2),:],y2,'o')

###à# now fit first step 
#mom= Momenta(xx,yy,Ezm.real)

data[1,0] = ztot # zpos[1]
#data[1,1] = np.sqrt(round(mom[0],1))
##### fit Gauss 
#initial_guess = (0.5,0,0,2.6,2.6,0,0.1)

popt, res0 = FitWithGauss(xx,yy,initial_guess,Ezm.real)
dataFit = twoD_Gaussian((xx, yy), *popt)
WaveFit[:,:,1] = np.reshape(dataFit,(npix,npix))
#factor = 2*np.sqrt(2*np.log(2))
wfit = (popt[3]*dx +popt[4]*dx)/2
data[1,1] = wfit
data[1,2] = res0
initial_guess = popt

print ('primo step,',round(ztot-zin,1),data[1,1], res0)

profiles=np.zeros((npix,2*niter))
xx2 = xx[npix2-dNfit:npix2+dNfit,npix2-dNfit:npix2+dNfit]
yy2 = yy[npix2-dNfit:npix2+dNfit,npix2-dNfit:npix2+dNfit]

for jit in range(niter):
    Ez0 = Ez
    z = dz*z0
    Ez = StepPropagation(Ez0,freq,unni,freq0,k0,z)
    Ezm = np.sqrt(Ez*np.conj(Ez))
#    mom= Momenta(xx,yy,Ezm.real)
    WaveFronts[:,:,2+jit] = Ez
    ztot = ztot + z
#    zpos[2+jit] = ztot
    data[2+jit,0] = ztot
#    data[2+jit,1] = np.sqrt(round(mom[0],1))
############ fit 2Gauss
#    initial_guess = (0.5,0,0,2.6,2.6,0,0.1)

#    popt, res0 = FitWithGauss(xx,yy,initial_guess,Ezm.real)
    popt, res0 = FitWithGauss(xx2,yy2,initial_guess,Ezm[npix2-dNfit:npix2+dNfit,npix2-dNfit:npix2+dNfit].real)
    dataFit = twoD_Gaussian((xx, yy), *popt)
    WaveFit[:,:,2+jit] = np.reshape(dataFit,(npix,npix))
    factor = 2*np.sqrt(2*np.log(2))
    wfit = (popt[3]*dx +popt[4]*dx)/2

    data[2+jit,1] = wfit
    data[2+jit,2] = res0
    initial_guess = np.abs(popt)

    print ('step:',jit,' prop.z =',round(ztot-zin,1),round(wfit,2),round(res0,2))
#    plt.figure()
#    plt.imshow(Ezm.real)
    plt.figure()
 
    profiles[:,jit] = Ezm.real[int(npix/2),:]/Ezm.real[int(npix/2),:].max()
    
plt.figure()
plt.plot(xx[int(npix/2),:],y2,'o')

plt.figure()
for jit in range(niter):   
    plt.plot(xx[int(npix/2),:],profiles[:,jit])


### estimate the waist and z0 fro fit
dfit = np.sqrt(2)*data[:,1] ### the real beam waist is larger 
wmin = dfit.min()
argmin = dfit.argmin()
print('beam waist found at #=',argmin,' for w=',wmin)
####### estimates

w0est = w0 * np.sqrt(foc**2/(XX**2+z0**2))
z0est = z0 * XXp / XX
print ('waist estimated =',w0est, ' for Rayleigh range estimated = ',z0est)
p0 = (500,1,10)
parfit, pcov = opt.curve_fit(Fitwaist, data[:,0]-zin,dfit, p0=p0)
data_fitted = Fitwaist(data[:,0]-zin, *parfit)
data_estimate=Fitwaist(data[:,0]-zin, Sp,w0est,z0est)
plt.figure()

plt.plot(data[:,0]-zin,dfit,'o-')
plt.plot(data[:,0]-zin,data_fitted[:],'o-',data[:,0]-zin,data_estimate[:],'--')

plt.show()
print ('bestfit w0:',parfit[1],' ; bestfit z0 : ', parfit[2])

"""
x0 = 0
y0 = 0

initial_guess = (0.5,x0,y0,2.6,2.6,0,0.1)

for i in range(1+niter):
    A=WaveFronts[:,:,i]
    Am= np.sqrt(A*np.conj(A))
#    print (i,zpos[i],np.sqrt(round(Momenta(xx,yy,Am.real)[0],1)))
    data[i,0] = zpos[i]
    data[i,1] = np.sqrt(round(Momenta(xx,yy,Am.real)[0],1))
    ### fit 2D ###### 
    data_noisy = Am.ravel()
    popt, pcov = opt.curve_fit(twoD_Gaussian, (xx, yy), data_noisy, p0=initial_guess)

    data_fitted = twoD_Gaussian((xx, yy), *popt)

    data_res = (data_fitted - data_noisy)/data_noisy.mean()
    res0 = np.sqrt((data_res**2).mean())

    factor = 2*np.sqrt(2*np.log(2))
    wfit = (popt[3]*dx +popt[4]*dx)/2
    data[i,2] = w0
    print (i,zpos[i],data[i,1],'FWHM=',wfit*factor, 'um; with res = ',round(res0.real,3))
"""

df = pd.DataFrame(data=data)
df.to_csv("beam_waist1.txt")

