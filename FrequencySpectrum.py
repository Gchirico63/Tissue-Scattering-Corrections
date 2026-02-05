# -*- coding: utf-8 -*-
"""
Created on Wed Feb  1 10:38:57 2023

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

    beta = np.arcsin(np.sin(alpha)/n)
    cab = np.cos(alpha-beta)    
#    phase = k0*(n*T*(1-1/cab) - z0*(1-n/cab))
    phase = k0*z0*(n/cab-1)
    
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
        SagMat = np.exp(1j * k0*((np.sqrt(rr+foc**2) - foc) ))
    elif (myflag == 1):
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
    print (P.shape)
    rr = FFx**2 + FFy**2
    N = FFx.shape[0]
    for ii in range (N):
        for jj in range(N):
            if Mask[ii,jj] == 1:
                P[ii,jj] = np.exp(-1j*z*np.sqrt( Uni[ii,jj] -4*np.pi*np.pi*rr[ii,jj] ))
    return P
 

    
def waist(z,w0,z0):
    return w0*np.sqrt(1+z**2 / z0**2)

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
w0 = 2 # um
z0 = np.pi * w0**2 / lam

FOV = 90*w0
npix = 1024

dx = 2*FOV / float(npix)
xScale = 2*FOV/float(npix)
yy, xx = np.mgrid[slice(-FOV,+FOV,dx), 
                  slice(-FOV,+FOV,dx)]   ### this is an 2D matrix

#zin = -100.0 ## initial position of the beam in um
zin =  +600 ## +300.0 ## initial position of the beam in um
niter = 20
zpos =np.zeros((niter+2))
WaveFronts =np.zeros((npix,npix,niter+2),dtype='complex')

zpos[0] = zin

GB = GaussianBeam(xx,yy,zin,k0,w0,z0)##############ATTTTTTTTTTTTTTTT
WaveFronts[:,:,0] = GB

plt.figure()
plt.imshow(GB.real)
plt.colorbar()

GBm = GB*np.conj(GB)
GBm = np.sqrt(GBm)
print ('moment at zin=',zin,Momenta(xx,yy,GBm.real),round(waist(zin,w0,z0)**2 / 2,1))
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
#    LENS = Phase_sag(xx,yy,RI,Thick,(RI-1)*foc,k0,radius)
    GB = GB*LENS
    
GB_FT = np.fft.fft2(GB)
freq = np.fft.fftfreq(npix,dx)
unni = np.ones(freq.size)


df=freq[1]-freq[0]
fmin = freq.min()
fmax = freq.max()
############ propagate first time at a distance close to the interesting plane
print ('now compitung the first plane and then iterating',niter,' times')
z = Sp-niter*0.5*dz*z0
ztot = zin + z
zpos[1] = ztot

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


print ('primo step,',round(ztot,1),Momenta(xx,yy,Ezm.real),waist(ztot,w0,z0)**2 / 2)

profiles=np.zeros((npix,2*niter))

for jit in range(niter):
    Ez0 = Ez
    z = dz*z0
    Ez = StepPropagation(Ez0,freq,unni,freq0,k0,z)
    Ezm = np.sqrt(Ez*np.conj(Ez))
    WaveFronts[:,:,2+jit] = Ez
    ztot = ztot + z
    zpos[2+jit] = ztot
    print ('step:',jit,' prop.z =',round(ztot,1),round(Momenta(xx,yy,Ezm.real)[0],1),round(waist(ztot,w0,z0)**2 / 2,1))
#    plt.figure()
#    plt.imshow(Ezm.real)
    plt.figure()
 
    profiles[:,jit] = Ezm.real[int(npix/2),:]/Ezm.real[int(npix/2),:].max()
    
plt.figure()
plt.plot(xx[int(npix/2),:],y2,'o')


for jit in range(niter):   
    plt.plot(xx[int(npix/2),:],profiles[:,jit])

plt.show()
data = np.zeros((1+niter,3))

x0 = 0
y0 = 0

initial_guess = (0.5,x0,y0,2.6,2.6,0,0.1)

for i in range(1+niter):
    A=WaveFronts[:,:,i]
    Am= np.sqrt(A*np.conj(A))
    print (i,zpos[i],np.sqrt(round(Momenta(xx,yy,Am.real)[0],1)))
    data[i,0]=zpos[i]
    data[i,1] = np.sqrt(round(Momenta(xx,yy,Am.real)[0],1))
    ### fit 2D 
    data_noisy = Am.ravel()
    popt, pcov = opt.curve_fit(twoD_Gaussian, (xx, yy), data_noisy, p0=initial_guess)

    data_fitted = twoD_Gaussian((xx, yy), *popt)

    data_res = (data_fitted - data_noisy)/data_noisy.mean()
    res0 = np.sqrt((data_res**2).mean())

    factor = 2*np.sqrt(2*np.log(2))
    w0 = (popt[3]*dx +popt[4]*dx)/2
    data[i,2] = w0
    print ('Full width Half max=',w0*factor, 'um; with res = ',res0)

df = pd.DataFrame(data=data)
df.to_csv("beam_waist1.txt")

#### fitting with 2D GAussian
"""
x0 = 0
y0 = 0

initial_guess = (0.5,x0,y0,2.6,2.6,0,0.1)

for i in range(1+niter):
    
    A = WaveFronts[:,:,i]
    Am = np.sqrt(A*np.conj(A)).real

df = pd.DataFrame(data=data)
df.to_csv("beam_waist1.txt")

plt.figure()
plt.plot(data[:,0],data[:,1],'o',data[:,0],data[:,2],'--')

plt.figure()
plt.imshow(data_res.reshape(npix, npix))
plt.colorbar()


plt.figure()
plt.imshow(data_fitted.reshape(npix, npix))
plt.colorbar()

plt.figure()
plt.imshow(Am)
plt.colorbar()

plt.show()
"""







