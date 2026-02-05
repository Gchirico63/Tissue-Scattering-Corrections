# -*- coding: utf-8 -*-
"""
Created on  May 2024

@author: Giberto Chirico
"""

"""
THIS IS THE PREDEFINTION BLOCK
"""

#importing required packages

from numpy import * 
from matplotlib.pyplot import *
import random
from mpl_toolkits.mplot3d import Axes3D
import os 
import pandas as pd
import time 

#%% calculating plane-wave modes / definition of required functions
#####################  routines   ######################
"""
Gaussbem : computes a complex Gaussian beam
Create_Mmatrices_Molly: compute the prism matrices in pixels 
Create_Mmatrices_absolute: compute the prism matricess in um
TPEF: compute the TPEF signal on the sample plane with the scattering phase on the entracne pupil ONLY
TPEFim: compute the TPEF image with the scattering phase on the entracne pupil ONLY
TPE_propagation: the full propagation 
PropagatorK: propagator in FFT space
DisScatters: scattering centers generator
width: compute the widht of the beam
widthm: idem, but alows to restrict the field
Tmat: generate the scattering amplitude 
"""
########################################################################

def Vis_Mat_Scatters(Ns,FOV,Ws,mode):
    ## mode is binary or colored
    FOV2 = FOV/2.
    MatScat_uS = np.zeros((N,N))
    Nscat = Ws.shape[0]
    colore = 5
    for k in range(Nscat):
        ii = np.mod(int(N*(Ws[k,0]+FOV2)/FOV),N)
        ij = np.mod(int(N*(Ws[k,1]+FOV2)/FOV),N)
    #print (k, Vscat[strato][k,0],ii,Vscat[strato][k,1],ij)
        if (mode=='binary'):
            MatScat_uS[ii,ij] = 1
        elif (mode=='colored'):
            MatScat_uS[ii,ij] = colore
        else:
            print ('error in Vis_Mat_Scatterers, on mode: mode can be binary or colored only')
        colore = colore + 5
    return (MatScat_uS)

#### MatScat =  Vis_Mat_Scatters(Ns,FOV,Vscat3D_s[strato,:,:]) 

############################################################################
def Gaussbeam(xx,yy,z,k0,w0,foc):
    """ parameters
    wav  = wavelength in um 
    w0= beam spot in um 
    k0 = 2pi / lambda 
    zR = Rayleigh range
    foc is focal length in micrometers 

    """
    zR = w0*w0*k0/2. 
    zf = z-foc   ### this is becasue we want z  =  is the focal plane
    rr = xx**2 +yy**2
    Gbeam = zR/(zR-1j*zf) * np.exp(-k0*rr/(2*(zR-1j*zf)))
    return Gbeam

###################################################
def E_Gauss(N,s):
    N0 = int(N/2)
    print (N0)
    x = np.linspace(0, N-1, N)
    y = np.linspace(0, N-1, N)
# full coordinate arrays
    xx, yy = np.meshgrid(x, y)
    print(xx.shape,xx[0,0:10])
    maschera = np.exp(-((xx-N0)**2)/s/s - ((yy-N0)**2)/s/s)
    return maschera
###########################################
def Mask_Circle(N,N0):
    N2 = int(N/2)
    maschera = np.zeros((N,N))

    for i in range(N):
        for j in range(N):
            if ((i-N2)**2 + (j-N2)**2) < N0**2:
                maschera[i,j] = 1
    print ("mask:",N,N0)
    return (maschera)
#####################################à
def Mask_Gauss(N,N0):
    N2 = int(N/2)
    maschera = np.zeros((N,N))

    for i in range(N):
        for j in range(N):
            if ((i-N2)**2 + (j-N2)**2) < N0**2:
                maschera[i,j] = 1
    print ("mask:",N,N0)
    return (maschera)
####################################################
def Create_Mmatrices_Molly(N,NN):
    N_modes = NN*NN   ###this is the original
    M = np.zeros((N, N, N_modes)) #initializing array of modes
    k = fft.fftfreq(NN, 1/NN)
    Kx, Ky = np.meshgrid(k,k) #pixel coordinates

    mm = 0
    for m in range(NN):      
        for n in range(NN):            
            gx = -pi + (n+1)*2*pi/NN #grating vector in x
            gy = -pi + (m+1)*2*pi/NN #grating vector in x
            M[:,:,mm] = np.resize((gx*Kx + gy*Ky), (N,N))
            mm += 1
    return M
###############################################
def Stat_C(G):
    m1 = np.angle(G).mean()
    m2 = (np.angle(G)**2).mean()
    ss = np.sqrt(m2-m1**2)
    MM = np.angle(G).max()
    mm = np.angle(G).min()
    return (ss,MM,mm)
########################################################################
def Create_Mmatrices_absolute(N,NN,x,dx,FOV,mex):
    ## mex is the number of modes to exlcude from the edge
    ### BETER MEX=0
    alfa_g = 1.0
    N_modes = NN*NN   ### number of modes
    M = np.zeros((N, N, N_modes)) #initializing array of modes for the scanning with the SLM 
#k = fft.fftfreq(NN, 1/NN)
    k = np.fft.fftfreq(x.size, dx)
#print (NN,1/NN, x.size,x[1]-x[0])

    Kx, Ky = np.meshgrid(k,k) # FT  coordinates
    #print (N,Kx.shape,k)
####### now create the scanning matrices M[N,N,NNxNN]
    mm = 0
    for m in range(mex,NN-mex):      
        for n in range(mex,NN-mex):            
            gx = -np.pi + (n+1)*2*np.pi/NN #grating vector in x
            gx = alfa_g * gx
            gy = -np.pi + (m+1)*2*np.pi/NN #grating vector in x
            gy = alfa_g * gy
            M[:,:,mm] = np.resize((gx*Kx *FOV + gy*Ky*FOV)
                              , (N,N))
            mm += 1
    return mm,M

#######################################################################
def TPEF(E_in, scat, sample): #two photon fluorescence signal
    "calculation of two photon signal based on pupil field"
#    I2ph = int(eta*1e3*sum(np.abs(sample * (np.fft.fft2(scat * E_in)/N/N))**4))
    I2ph = int(   eta*1e3 * sum( np.abs( sample * np.fft.fftshift(np.fft.fft2(scat * E_in)/N/N)**4)))
    return np.random.poisson(I2ph)
#########################################################################
def TPEF_im(E_in, scat, sample): #two photon fluorescence image
    "calculation of two photon image based on pupil field"
    I2ph = eta*1e3*(np.abs(sample * np.fft.fftshift( (np.fft.fft2(scat * E_in)/N/N))**4))
    return I2ph
############################################################################
def TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,GS_prop,N,Uz):

    """
    ################# this is the routine for the propagation of the field
    in a scatterign medium
    xx,yy: coordinates
    zin = initial z coordinate along the optical axis
    zfin = final z coordinate along the optical axis.
    dz = step in propagation along OA
    DDX step in xy plane, pixel size
    k0 = 2pi/lambda 
    foc = focal length
    Ns = number of scattering centers 
    t0 is the ampitude of scattering of the single scatteree
    GSCat is the matrix 3D of the particels scattering
    NN = size of the image 
    Uz: starting field at z
    """
    Nprop = int ((zfin-zin)/dz)
    NN2 = int(N/2)  ## half the size of the image IS IT NEEDED ? NO
    NN2x2 = 2*NN2    ## half size of the doubled image for the G00 matrix IS IT NEEDED ? NO
    NNx2 = 2*NN2x2   ### size of the doubled image for the G00 matrix IS IT NEEDED ? NO

    z = zin
    for k in range  (Nprop):
        Gbeam_dz = ProgatorK(xx[0,:],Uz,k0,-dz)
        Udz = Gbeam_dz  +  Uz*t0*GS_prop[:,:,k]    #beam propagated by dz
        Uref_z = Gbeam = Gaussbeam(xx,yy,z,k0,w0,foc)
        z= z + dz
        Uz = Udz

    return (z,Uz)

"""  compute the propagated beam along the optica alxis on a horizontal slab centered on the optica axis
    output is a matrix whose rows are the intensity of the beam on this cross-section
    """
def TPE_propagation_xsection(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,GS_prop,N,Uz):

    """
    ################# this is the routine for the propagation of the field
    in a scatterign medium
    xx,yy: coordinates
    zin = initial z coordinate along the optical axis
    zfin = final z coordinate along the optical axis.
    dz = step in propagation along OA
    DDX step in xy plane, pixel size
    k0 = 2pi/lambda 
    foc = focal length
    Ns = number of scattering centers 
    t0 is the ampitude of scattering of the single scatteree
    GSCat is the matrix 3D of the particels scattering
    NN = size of the image 
    Uz: starting field at z
    ouput: 
    a matrix IBeam in which
        IBeam[k,:] is the Intensity profile along the central profile of the FOV at the layer k
    """
    Nprop = int ((zfin-zin)/dz)
    NN2 = int(N/2)  ## half the size of the image
    NN2x2 = 2*NN2    ## half size of the doubled image for the G00 matrix
    NNx2 = 2*NN2x2   ### size of the doubled image for the G00 matrix

    IBeam = np.zeros((Nprop,N))

    z = zin
    for k in range  (Nprop):
        Gbeam_dz = ProgatorK(xx[0,:],Uz,k0,-dz)
        Udz = Gbeam_dz  +  Uz*t0*GS_prop[:,:,k]    #beam propagated by dz
        Uref_z = Gbeam = Gaussbeam(xx,yy,z,k0,w0,foc)
        z= z + dz
        Uz = Udz
        IBeam[k,:] = (np.abs(Uz)[NN2,:])**2

    return (z,IBeam)
"""
distributon of the statters, Ns number of them 
"""
def DisScatters(Ns,x):
    """ 
    compute the coordinates of a single layer of scattering 
    composed of Ns scatterer 
    """
    xM = x.max()
    csi = np.zeros((Ns,2))
    csiX = xM-2*xM*np.random.rand(Ns)
    csiY = xM-2*xM*np.random.rand(Ns)
    csi[:,0] = csiX
    csi[:,1] = csiY
    return csi
#######################
def VScatters(Ns,x,zin,zfin,dz):
    """
    compute the coordinates of the scatters over the entire volume
    zin = initial OA coordinate
    zfin = final OA coordintate
    dz = step along OA
    x is the x coordinate of the image. It can be over the 1FOV matrix or on the 2x FOV matrix
    Ns  number of scatters

    output: coordinates of all the points
    Vscat is a list containing Nprop items, each of which is a [2,Ns] vector with  the x,y coordinates on the Nprop planes 
    """

    Nprop = int((zfin-zin)/dz)
    Vscat = []
    for k in range(Nprop):
        csi = DisScatters(Ns,x)
        Vscat.append(csi)
    return Vscat

###########################
def Gscatt_Volume(N,Ns,x,zin,zfin,dz,DDx):
    """
    this is the basic function for the computation of the Gscatt matrix from scratch
    zin = initial OA coordinate
    zfin = final OA coordintate
    dz = step along OA
    x is the x coordinate of the image
    Ns  number of scatters
    N is the size of the image 
    DDx = pixel size in um
    
    output
    the complete Gscat matrix N,N,Nprop
    """
    NN2 = int(N/2)  ## half the size of the image
    NN2x2 = 2*NN2    ## half size of the doubled image for the G00 matrix
    NNx2 = 2*NN2x2   ### size of the doubled image for the G00 matrix
    x2 = DDx* np.linspace(-NN2x2,NN2x2-1,NNx2)
    y2 = DDx* np.linspace(-NN2x2,NN2x2-1,NNx2)

    xx2,yy2 = np.meshgrid(x2,y2)

    Nprop = int((zfin-zin)/dz)   # numer of slices

    Gscat = np.zeros((N,N,Nprop),dtype='complex')   ### initializaztion
    rr0 = np.sqrt((xx2)**2 + (yy2)**2 + dz**2)
    G0_r0 = np.exp(1j*k0*rr0)/(4*np.pi*rr0)  ### this is the twice matrix with the G0 wave
    
    Vscat = VScatters(Ns,xx[0,:],zin,zfin,dz)  ## WARNING this is a LIST each contain csi[0:Ns,0-1], positions only 
                                         ### it is a random vectors
    if (len(Vscat) != Nprop):
        print ('ERRROR in Gscat_volume')

    for k in range (Nprop):
        Gscat[:,:,k] = 0   ## contribution of the scattering, aready done aboive but never mind
        for i in range(Ns):
            x0 = [int(Vscat[k][i,0]/DDx),int(Vscat[k][i,1]/DDx)]
            A = np.roll(np.roll(G0_r0,+x0[0],axis=0),x0[1],axis=1)
            Gscat[:,:,k] = Gscat[:,:,k] + A[NN2x2-NN2:NN2x2+NN2,NN2x2-NN2:NN2x2+NN2]  ### G0(xx,yy,dz,x0,k0)

    ### transform the list Vscat in a3 D matrix to pass it to the main
    Vscat3D = np.zeros((Nprop,Ns,2))
    for k in range (Nprop):
        Vscat3D[k,:,:] = Vscat[k]

    return (Gscat,Vscat3D)
###############################################################################à
def Gscatt_Volume_reloaded(N,Ns,x,zin,zfin,dz,DAx,DAy,DDx,Vscat3D):
    """
    this is the basic function for the computation of the Gscatt matrix from scratch
    zin = initial OA coordinate
    zfin = final OA coordintate
    dz = step along OA
    x is the x coordinate of the image
    Ns  number of scatters
    N is the size of the image 
    DDx = pixel size in um
    DAz and DAy are the shifts in um of the scattering volume
    Vscat3D is the 3D matrix (Nprop,Ns,2) containng the positions of the scatterers
    NOITCE, the Vsat3D is a 3D matrix, it is not the list of 2D vectors. It is the output of the first call to Gscat_volume
    output
    the complete Gscat matrix N,N,Nprop

    AND 

    the 3D matrix of the position of the scatters
    """
    NN2 = int(N/2)  ## half the size of the image
    NN2x2 = 2*NN2    ## half size of the doubled image for the G00 matrix
    NNx2 = 2*NN2x2   ### size of the doubled image for the G00 matrix
    x2 = DDx* np.linspace(-NN2x2,NN2x2-1,NNx2)
    y2 = DDx* np.linspace(-NN2x2,NN2x2-1,NNx2)

    xx2,yy2 = np.meshgrid(x2,y2)

    Nprop = int((zfin-zin)/dz)   # numer of slices

    Gscat_shift = np.zeros((N,N,Nprop),dtype='complex')   ### initializaztion
    rr0 = np.sqrt((xx2)**2 + (yy2)**2 + dz**2)
    G0_r0 = np.exp(1j*k0*rr0)/(4*np.pi*rr0)  ### this is the twice matrix with the G0 wave
    
    N1,N2,N3 = Vscat3D.shape
    if (N1 != Nprop):
        print ('ERRROR in Gscat_volume_reloaded')
#########  shift the Vscat matrix 
        
    Vscat3D_shift = np.zeros((Nprop,Ns,2))

    for strato in range(Nprop):
        for k in range(Ns):
            Vscat3D_shift[strato,k,0]  = Vscat3D[strato,k,0] + DAx
            Vscat3D_shift[strato,k,1]  = Vscat3D[strato,k,1] + DAy
########## check the Vscat in input 
    
###################   NOW conpute the Gscat shifted

    for k in range (Nprop):
        Gscat_shift[:,:,k] = 0   ## contribution of the scattering, already done aboive but never mind
        for i in range(Ns):
            x0 = [int(Vscat3D_shift[k,i,0]/DDx),int(Vscat3D_shift[k,i,1]/DDx)]
            #print ('x0 ', k,i,x0)
            A = np.roll(np.roll(G0_r0,+x0[0],axis=0),x0[1],axis=1)
            Gscat_shift[:,:,k] = Gscat[:,:,k] + A[NN2x2-NN2:NN2x2+NN2,NN2x2-NN2:NN2x2+NN2]  ### G0(xx,yy,dz,x0,k0)

    return (Gscat_shift,Vscat3D_shift)

########################################################################
############################     SUB   #################################
"""
    Propagator in the Fourier space 
    x is the 1D vecotr of the x coordinate (y must be the same) they are used in the main code
        to compute the meshgrid

    U0 is the field at z_in
    dz is the displacement in z
    k0 = 2pi/wavelength
    putput: 
    Uz is the field propagated at z= z_in + dz
"""
def ProgatorK(x,U0,k0,dz):

    if U0.shape[0] != U0.shape[1]:
        print ('error')

    NN = U0.shape[0]
    NNx = x.shape[0]
    dx = x[1]-x[0]

    if (NN != NNx): 
        print ('error')
    #print ('NN=',NN,'; dx=',dx)

    Ufft = np.fft.fft2(U0)    ####2D FFT  of the oriignal field 
    Ffreq = 2*np.pi* np.fft.fftfreq(NN,dx)#### q is not the frequnecy!!!!!!
    ffx,ffy = np.meshgrid(Ffreq,Ffreq) 
    F2 = ffx*ffx + ffy*ffy
    phase = F2*dz/2/k0
    
    ### print ('max phase:', phase.max(),F2.max(),k0)
    
    E = np.exp(-1j*phase) #à# propagator
    
    Uz = np.fft.ifft2(E*Ufft)
    return(Uz)
########################  width
""" 
This is only for the full image and centered!!! 
"""
def widthG(xx,yy,U):
    rr= xx*xx+yy*yy
    Norma = np.sum(np.abs(U))
    w2 = np.sqrt(np.sum(rr*np.abs(U))/Norma)
    return(w2)
########################  width
"""
This is for a part of the image and also non centered
"""
def widthG_m(xx,yy,U,m):
    NNw = xx.shape[0]
    NN2w = int(NNw/2)
    #print ('first  m:',m)
   
    rr  = xx*xx+yy*yy
     
    Norma = np.sum(np.abs(U[NN2w-m:NN2w+m,NN2w-m:NN2w+m]))
    
    Aw = rr*np.abs(U)
    mom2 = np.sum(Aw[NN2w-m:NN2w+m,NN2w-m:NN2w+m]/Norma)

    ### first step evaluation of the average 
    A1x = xx*np.abs(U)
    A1y = yy*np.abs(U)
    
    xm = np.sum(A1x[NN2w-m:NN2w+m,NN2w-m:NN2w+m])/Norma
    ym = np.sum(A1y[NN2w-m:NN2w+m,NN2w-m:NN2w+m])/Norma
    
    w2 = np.sqrt(mom2 - xm**2 - ym**2)
    return(w2)

"""
compute the simple beam waist
"""
def widthG_theo(z,w0,zR):
    return w0*sqrt(1+(z/zR)**2)
###################################
"""
T matrix for a single scatter,
 RI+dRI is the ref. in; a is the radius
"""
def Tmat(RI,dRI,a,k0):
    Vol = (4*np.pi*a**3)/3
    alfa0 = 2*RI*dRI*Vol
    #kstar2 = (8*np.pi*a)/(3*alfa0)
    k2alfa = (8*np.pi*a)/3.
    #Tm = alfa0*kstar2*k0*k0/(kstar2-k0*k0+1j*alfa0*kstar2*(k0**3)/(4*np.pi))
    Tm = alfa0*k2alfa*k0*k0/(k2alfa-k0*k0*alfa0+1j*k2alfa*(k0**3)/(4*np.pi))
    
    #print (k2alfa,k0*k0)
    return Tm
############################################################
def Create_animatedGif(dirnome, suffisso):
    from PIL import Image
    import glob
    import os 
    
    if not os.path.exists(dirnome): 
	    os.makedirs(dirnome) 

    os.chdir(dirnome)
    path = os.getcwd()
    print ("Animated Gif created in ",path)

# create an empty list called images
    images = []
# get all the images in the 'images for gif' folder
    for filename in sorted(glob.glob(dirnome+"\\*.jpg")): # loop through all png files in the folder
        im = Image.open(filename) # open the image
        im_small = im.resize((1200, 1500), resample=0) # resize them to make them a bit smaller
        images.append(im_small) # add the image to the list
# calculate the frame number of the last frame (ie the number of images)
    last_frame = (len(images)) 
# save as a gif   
    images[0].save('AnimatedBeam'+str(suffisso)+'.gif',
               save_all=True, append_images=images[1:], optimize=False, duration=500, loop=0)
    return (last_frame)
#####################################################################################################
def SaveAnimatedGif_Gscat(dirnome,Gscat):    
    if not os.path.exists(dirnome): 
	    os.makedirs(dirnome) 
    os.chdir(dirnome)
    path = os.getcwd()
    print ('#######  total number of Gscat images = ',Gscat.shape[2])

    figG, ax = subplots(1,figsize=(3,3))
    for k in range(Gscat.shape[2]):
        im2 = ax.contourf(xx,yy,np.abs(t0*Gscat[:,:,k]))
        ax.set_title('magnitude of Gscat['+str(k)+']')
        fname = 'layer' + str(k)+'.jpg'
        #print ('saving in ',fname)
        figG.savefig(fname)

    Create_animatedGif(dirnome, 'Gscat'  )
    return (0)
####################################################################################################
def SaveAnimatedGif_Vscat(dirnome,Vscat):

    Mat3D = np.zeros((N,N,Nprop))  ##################### this is the matrix3D  grayscale of the volume 
    if not os.path.exists(dirnome): 
	    os.makedirs(dirnome) 
    os.chdir(dirnome)
    path = os.getcwd()
    print ('#######  total number of Vscat images = ',Vscat.shape[0])

    figG, ax = subplots(1,figsize=(3,3))
    
    for k in range(Vscat.shape[0]):
        MatScat =  Vis_Mat_Scatters(Ns,FOV,Vscat[k,:,:],'binary') ### binary or colored 
        Mat3D[:,:,k] = MatScat
        im2 = ax.imshow(MatScat)
        ax.set_title('Vscat '+str(k)+' layer')
        fname = 'Vlayer' + str(k)+'.jpg'
        #print ('saving in ',fname)
        figG.savefig(fname)

    Create_animatedGif(dirnome, 'Vscat'  )
    return Mat3D
#####################################################################################################
def Save_Vscat_matrix3D(Vscat):

    Mat3D = np.zeros((N,N,Nprop))  ##################### this is the matrix3D  grayscale of the volume 
    
    for k in range(Vscat.shape[0]):
        MatScat =  Vis_Mat_Scatters(Ns,FOV,Vscat[k,:,:],'binary') ### binary or colored 
        Mat3D[:,:,k] = MatScat

    return Mat3D
#####################################################################################################

#####################################################################################################
def CleanPropagationFR(U0,zin,k0,dz,Nsteps):
    z = zin
    Uz = U0
    for k in range  (Nsteps):
        dU_dz = ProgatorK(xx[0,:],Uz,k0,-dz)
        Uz = Uz  +  dU_dz               #beam propagated by dz
        z= z + dz
    return z,Uz
#####################################################################################################
def SaveAnimatedGif_Modes(dirnome,MM,mstep):    
    if not os.path.exists(dirnome): 
	    os.makedirs(dirnome) 
    os.chdir(dirnome)
    path = os.getcwd()
    print ('#######  total number of Modes = ',MM.shape[2],'; saved one every ',mstep)
    Prefix = 'Mode'
    countMode = 0
    figG, ax = subplots(1,figsize=(3,3))
    for k in np.arange(0,MM.shape[2],mstep):

        z,Mref = CleanPropagationFR(E_in * (0.3 + 0.7*np.exp(1j*M[:,:,k])) ,zin,k0,dz,Nprop)

        im2 = ax.imshow(np.abs(Mref))
        ax.set_title('magnitude of Mode '+str(k))
        fname = Prefix + str(k)+'.jpg'
        print ('saving in ',fname,k,countMode)
        figG.savefig(fname)
        countMode = countMode + 1

    Create_animatedGif(dirnome, Prefix)
    return (0)
######################################################################################################
def SaveAnimatedGif_Ibeam(dirnome,Gscat):
    if not os.path.exists(dirnome): 
	    os.makedirs(dirnome) 
    os.chdir(dirnome)
    path = os.getcwd()

    fprefix = 'Ibeam'
    stepImages = 1
    figI,axI = subplots(2,1,figsize=(6,4), dpi=100, height_ratios=[1, 2])
        
    for xshift0 in np.arange(-3,4,stepImages):
        print ('xshift = ',xshift0)
        G1 =  np.roll(Gscat,+xshift0,axis=0)
        Uz = Gaussbeam(xx,yy,zin,k0,w0,foc)
        z, Ib = TPE_propagation_xsection(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,G1,N,Uz)
#### Ib is a [Nprop, N] matrix of intensities
        my_cmap = matplotlib.cm.get_cmap('jet')
        axI[1].imshow(np.roll(Ib,+xshift0,axis=1),cmap = my_cmap,aspect='auto')
        axI[1].axis('off')
        axI[0].plot(xx[0,:],np.roll(Ib[Nprop-1,:],xshift0,axis=0))
        axI[0].set_xlabel('x [um]')
        axI[0].xaxis.set_label_position('top')
        axI[0].xaxis.tick_top()
        tight_layout() 
        fname = fprefix+str(xshift0)+'.jpg'
        #print ('saving in ',fname)
        figI.savefig(fname)
    #    print ('saving in ',dirnome)
    Create_animatedGif(dirnome,dRI)
    return (0)
################################################
####################à  Major routine!!
#################### DIGITAL HOLOGRAPHY
################################################
def DigitalH_iter(method, Ph_rnd, N, N_modes,iter,wfin_ref):
    ### wfin_ref is the minimum size of the beam spot size
    ### Ph_rnd serves to initializ ethe C matrix not to zero, a small random phase 
    I2ph = zeros((3))  ### initialize the himages
    ampC = zeros(N_modes, dtype = "complex") #initializing mode correction amplitudes
    C = zeros((N,N), dtype = "complex")   #initializing correction mask  HERE HERE HERE !! 
    amp_rnd = np.pi* Ph_rnd *np.random.rand(N,N) 
    signals = zeros((iter, N_modes)) 
    theta = array([0, 2*pi/3, 4*pi/3]) #reference phase values
    f = 0.3 #energy fraction going into the testing M
     
    C = np.exp(1j*amp_rnd)
    N2 = int(N/2)
    for i in range(iter):
        for m in range(N_modes): #mode-stepping loop   
            for p in range(size(theta)): #phase-stepping loop                  
                if method == "F-SHARP":
                    E_SLM = sqrt(f) * exp(1j*M[:,:,m] + 1j*theta[p]) + sqrt(1-f) * exp(1j*angle(C))   #F-SHARP overlaps two "real" beams 
                elif method == "DASH":
                    E_SLM = exp(1j * angle(sqrt(f) * exp(1j*M[:,:,m] + 1j*theta[p]) + sqrt(1-f) * exp(1j*angle(C)))) #in DASH, the two beams are created by a single phase-only SLM                
#I2ph[p] = TPEF(E_SLM, scat, sample) #get 2-photon signal   ###OLD MOLLY MAY METHOD
                z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,E_SLM*E_in)    ## NEW DETAILED PROPAGATION
                I2ph[p] = np.sum(np.abs(Udz*sample)**4)  #get 2-photon signal
                
            signals[i, m] = np.mean(I2ph) #mean signal over all phase steps
            ampC[m] = np.sum(sqrt(I2ph) * exp(+1j*theta)) / size(theta) #retrieving a = |a|*exp(1j*phi_m), we multiply with exp(+1j*theta) instead of exp(-1j*theta), because we want to directly calculate the correction phase )
                
            if method == "DASH":
                C += ampC[m] * exp(1j*M[:,:,m]) #for DASH, immediately update the correction mask
            
            if (flagVerbose=='y'):
                if (m % 20 == 0):
                    stat0 = Stat_C(C)
                    print ('mode:',N_modes - m,'; iter:', iter-i, ',signal =',round(signals[i,:].mean(),2),'; Cstat=', np.round(stat0[0],2),np.round(stat0[1],2),np.round(stat0[2],2) )   
        
        if method == "F-SHARP":
            C = np.sum(ampC * exp(1j * M), 2) #for F-SHARP, a correction pattern is calculated after every full mode iteration

        stat0 = Stat_C(C)
        z_int,Udz_int = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,exp( 1j*angle(C))*E_in) 
        larghezza = widthG_m(xx,yy,Udz_int,int(N2/2))
        print('iteration=',iter-i,' - signal:',round(signals[i,:].mean(),2),'RMS angle=', np.round(stat0[0],2),'angle_stat:',np.round(stat0[1],2),np.round(stat0[2],2),', CURRENT width=', np.round(larghezza,2))
        
        if (larghezza < wfin_ref):
            print ('--->>> iteration  stopped before maximum iteration,, width=',round(larghezza,2), '[um]')
            break    

    return C,signals
##################################################################################################
def Compute_fingerLobes(alfaM2,alfaM3,alfaM4,dalfa2,dalfa3,dalfa4,CorrectionAngle,dirnome):
    """ 
    Compute the fingerprints
    2 lobes, 3 lobes , 4 lobes and the doughnut
    Correctin Angle is to correct the propagation
    """

    os.chdir(dirnome)

    Nalfa2 = 0
    Nalfa3 = 0
    Nalfa4 = 0
    for alfax in np.arange(-alfaM2,alfaM2,dalfa2):
        Nalfa2 = Nalfa2 +1 
    for alfax in np.arange(-alfaM3,alfaM3,dalfa3):
        Nalfa3 = Nalfa3 +1 
    for alfax in np.arange(-alfaM4,alfaM4,dalfa4):
        Nalfa4 = Nalfa4 +1 

    NALFA = max(Nalfa2,Nalfa3,Nalfa4)

    FigFing1,axFing1 = subplots(4,NALFA)  ### fingerprint
    FigFing2,axFing2 = subplots(4,NALFA)  ### fingerprint propagated through the tissue
    FigFing3,axFing3 = subplots(4,NALFA)  ### finger print propagated and corrected by CorrectionAngle
    
    Gbeam0 = E_in = Gaussbeam(xx,yy,zin,k0,w0,foc)#### Gaussbeam(xx,yy,z,k0,w0,foc)

    FingerP = np.zeros((4*NALFA,3,Gbeam0.shape[0],Gbeam0.shape[1]),dtype = 'complex')

    axFing1[0,0].text(-0.2, 0.1, 'Fingerprint', transform=axFing1[0,0].transAxes, 
        size=4, rotation = 90)

    axFing2[0,0].text(-0.2, 0.1, 'perturbed', transform=axFing2[0,0].transAxes, 
        size=4,rotation = 90)

    axFing3[0,0].text(-0.2, 0.1, 'Corrected', transform=axFing3[0,0].transAxes, 
        size=4,rotation = 90)
####################### 2 lobes 
    Nalfa0 = 0 
    Nalfa = 0
    
    for alfax in np.arange(-alfaM2,alfaM2,dalfa2):
        alfay = np.sqrt(alfaM2**2 - alfax**2)
        #print (alfax,alfay)
    
        GbeamT = Gbeam0* ( np.exp(1j*xx*alfax+1j*yy*alfay) + np.exp(-1j*xx*alfax-1j*yy*alfay) )
    ############# compute the umpoerturbed fingerprint
        Uz = GbeamT
        for k in range  (Nprop):    ########propagation stepwise IN VACUUM
            Gbeam_Zfin = ProgatorK(xx[0,:],Uz,k0,-dz)
            Uz = Gbeam_Zfin
        FingerP[Nalfa,0,:,:]  = Gbeam_Zfin
    ########propagation stepwise IN TISSUE
        z , Udz      = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,GbeamT) 
        z , Udz_corr = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,GbeamT*np.exp(1j*CorrectionAngle)) 
        
        FingerP[Nalfa,1,:,:]  = Udz
        FingerP[Nalfa,2,:,:]  = Udz_corr
  
        axFing1[0,Nalfa-Nalfa0].imshow(np.abs(FingerP[Nalfa,0,:,:]),cmap='hot')
        axFing1[0,Nalfa-Nalfa0].axis('off')
        axFing2[0,Nalfa-Nalfa0].imshow(np.abs(FingerP[Nalfa,1,:,:]),cmap='jet')
        axFing2[0,Nalfa-Nalfa0].axis('off')
        axFing3[0,Nalfa-Nalfa0].imshow(np.abs(FingerP[Nalfa,2,:,:]),cmap='jet')
        axFing3[0,Nalfa-Nalfa0].axis('off')
            
        Nalfa = Nalfa + 1

    Nalfa2 = Nalfa

####################### 3 lobes 
    axFing1[1,0].text(-0.2, 0.1, 'Fingerprint', transform=axFing1[1,0].transAxes, 
        size=4, rotation = 90)
    axFing2[1,0].text(-0.2, 0.1, 'Perturbed', transform=axFing2[1,0].transAxes, 
        size=4, rotation = 90)
    axFing3[1,0].text(-0.2, 0.1, 'Corrected', transform=axFing3[1,0].transAxes, 
        size=4, rotation = 90)

    for alfax in np.arange(-alfaM3,alfaM3,dalfa3):
        alfay = np.sqrt(alfaM3**2 - alfax**2)
        #print (alfax,alfay)
    
        GbeamT = Gbeam0* ( np.exp(1j*xx*alfax+1j*yy*alfay) + np.exp(-1j*xx*alfax-1j*yy*alfay) + np.exp(1j*xx*1.4*alfay-1j*yy*1.4*alfax))
        Uz = GbeamT
        for k in range  (Nprop):    ########propagation stepwise IN VACUUM
            Gbeam_Zfin = ProgatorK(xx[0,:],Uz,k0,-dz)
            Uz = Gbeam_Zfin
        FingerP[Nalfa,0,:,:]  = Gbeam_Zfin
    
        z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,GbeamT) 
        FingerP[Nalfa,1,:,:]  = Udz

        z , Udz_corr = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,GbeamT*np.exp(1j*CorrectionAngle)) 
        FingerP[Nalfa,2,:,:]  = Udz_corr

        axFing1[1,Nalfa-Nalfa2].imshow(np.abs(FingerP[Nalfa,0,:,:]),cmap='hot')
        axFing1[1,Nalfa-Nalfa2].axis('off')
        axFing2[1,Nalfa-Nalfa2].imshow(np.abs(FingerP[Nalfa,1,:,:]),cmap='jet')
        axFing2[1,Nalfa-Nalfa2].axis('off')
        axFing3[1,Nalfa-Nalfa2].imshow(np.abs(FingerP[Nalfa,2,:,:]),cmap='jet')
        axFing3[1,Nalfa-Nalfa2].axis('off')
            
        Nalfa = Nalfa + 1
    Nalfa3 = Nalfa
####################### 4 lobes 

    axFing1[2,0].text(-0.2, 0.1, 'Fingerprint', transform=axFing1[2,0].transAxes, 
        size=4,rotation = 90)

    axFing2[2,0].text(-0.2, 0.1, 'Perturbed', transform=axFing2[2,0].transAxes, 
        size=4,rotation = 90)

    axFing3[2,0].text(-0.2, 0.1, 'Corrected', transform=axFing3[2,0].transAxes, 
        size=4,rotation = 90)

    for alfax in np.arange(-alfaM4,alfaM4,dalfa4):
        alfay = np.sqrt(alfaM4**2 - alfax**2)
        #print (alfax,alfay)
    
        GbeamT = Gbeam0* ( np.exp(1j*xx*alfax+1j*yy*alfay) + np.exp(-1j*xx*alfax-1j*yy*alfay) + np.exp(1j*xx*1.2*alfay-1j*yy*1.4*alfax)+ np.exp(-1j*xx*1.3*alfay+1j*yy*1.4*alfax))
        Uz = GbeamT
        for k in range  (Nprop):    ########propagation stepwise IN VACUUM
            Gbeam_Zfin = ProgatorK(xx[0,:],Uz,k0,-dz)
            Uz = Gbeam_Zfin
        FingerP[Nalfa,0,:,:]  = Gbeam_Zfin
    
        z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,GbeamT) 
        FingerP[Nalfa,1,:,:]  = Udz

        z , Udz_corr = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,GbeamT*np.exp(1j*CorrectionAngle)) 
        FingerP[Nalfa,2,:,:]  = Udz_corr

        axFing1[2,Nalfa-Nalfa3].imshow(np.abs(FingerP[Nalfa,0,:,:]),cmap='hot')
        axFing1[2,Nalfa-Nalfa3].axis('off')
        axFing2[2,Nalfa-Nalfa3].imshow(np.abs(FingerP[Nalfa,1,:,:]),cmap='jet')
        axFing2[2,Nalfa-Nalfa3].axis('off')
        axFing3[2,Nalfa-Nalfa3].imshow(np.abs(FingerP[Nalfa,2,:,:]),cmap='jet')
        axFing3[2,Nalfa-Nalfa3].axis('off')
        
        Nalfa = Nalfa + 1
        Nalfa4 = Nalfa
###############   DOUGHNUTS 
    Ofin = 2.4
    Oin  = 1
    StepOrder = (Ofin - Oin)/NALFA
    Nsteps =int((zfin-zin)/dz)
    axFing1[3,0].text(-0.2, 0.1, 'Fingerprint', transform=axFing1[3,0].transAxes, 
        size=4,rotation = 90)
    axFing2[3,0].text(-0.2, 0.1, 'Perturbed', transform=axFing2[3,0].transAxes, 
        size=4,rotation = 90)
    axFing3[3,0].text(-0.2, 0.1, 'Corrected', transform=axFing3[3,0].transAxes, 
        size=4,rotation = 90)

    for order in np.arange(Oin , Ofin , StepOrder):
        Mdough = Doughnut(xx,yy,E_in, order)
        z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,Mdough) 
        FingerP[Nalfa,1,:,:]  = Udz
        
        z,Gbeam_Zfin = CleanPropagationFR(Mdough*E_in,zin,k0,dz,Nsteps)
        FingerP[Nalfa,0,:,:]  = Gbeam_Zfin

        z , Udz_corr = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,Mdough*np.exp(1j*CorrectionAngle)) 
        FingerP[Nalfa,2,:,:]  = Udz_corr

        axFing1[3,Nalfa-Nalfa4].imshow(np.abs(FingerP[Nalfa,0,:,:]),cmap='hot')
        axFing1[3,Nalfa-Nalfa4].axis('off')
        axFing2[3,Nalfa-Nalfa4].imshow(np.abs(FingerP[Nalfa,1,:,:]),cmap='jet')
        axFing2[3,Nalfa-Nalfa4].axis('off')
        axFing3[3,Nalfa-Nalfa4].imshow(np.abs(FingerP[Nalfa,2,:,:]),cmap='jet')
        axFing3[3,Nalfa-Nalfa4].axis('off')
            
        Nalfa = Nalfa + 1
    #show()  ## block=False)
    ts = time.time()
    stampo = str(ts).split('.')[1]

    fnome1 = 'FingerPrint_' + stampo + 'pdf'
    fnome2 = 'FingerPrint_Perturbed_' + stampo + 'pdf'
    fnome3 = 'FingerPrint_Corrected_' + stampo + 'pdf'
    FigFing1.savefig(fnome1)
    FigFing2.savefig(fnome2)
    FigFing3.savefig(fnome3)

    return (FingerP)
#####################################################################
def Doughnut(xx,yy,E_in, order):
    Mat = E_in*np.exp(1j*order*np.arctan2(yy,xx))
    return Mat
#######################################################################
def Test_propagation(E_in):
    """  
    Only to test the width of the beam at the entrance
    the sample plane, unperturbed and scattered
    """
    N2 = int(N/2)
    Uz = E_in
    win = widthG_m(xx,yy,E_in,N2)
    for k in range  (Nprop):    ########propagation stepwise IN VACUUM
        Gbeam_dz = ProgatorK(xx[0,:],Uz,k0,-dz)
        Uz = Gbeam_dz
    mw = N2
    wfin = widthG_m(xx,yy,Uz,mw)   ###this is the  reference width
    ###############propagation stepwise IN TISSUE 
    z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,E_in)
    wfin_pert = widthG_m(xx,yy,Udz,mw)
    print ('--> w_in=',round(win,2),';  wfin_unpert =',round(wfin,2),'; wfin_pert =',round(wfin_pert,2))
    return win,wfin,wfin_pert,Udz
########################################################################
def Plot_Fields(Uz,w_in,Udz,w_fin,Uref_z,w_Rfin,dirN):
    """ 
    plot the reference fields in nput and on the plane and the perturbed field
    first figure is with the plots of the cross-section of the absolute vaues of the fields
    second  figure is with the distributions of the TPE beams
    """
    dirnome = dirN
    os.chdir(dirnome)
    path = os.getcwd()
    Nloc = Uz.shape[0]
    N2 = int(Nloc/2)
    figCh, axCh = subplots(3,3,figsize=(10,10))
    figCh.suptitle(' -- Field propagation -- ') 
    axCh[0,0].plot(xx[0,:],np.abs(Uz)[:,N2])
    axCh[0,0].set_title('Initial U'),
    axCh[0,0].text(0,0.2,'w = '+str(np.round(w_in,2))+' um')
    axCh[0,0].set_xlabel(' x [um]')

    axCh[0,1].plot(xx[0,:],np.abs(Udz)[:,N2])
    axCh[0,1].set_title('propagated U')
    axCh[0,1].text(0.5,0.2,'w = '+str(np.round(w_fin,2))+' um')
    axCh[0,1].set_xlabel(' x [um]')

    axCh[0,2].plot(xx[0,:],np.abs(Uref_z)[:,N2])
    axCh[0,2].set_title('theor. U')
    axCh[0,2].text(0,0.5,'w = '+str(np.round(w_Rfin,2))+' um')
    axCh[0,2].set_xlabel(' x [um]')
    

    axCh[1,0].imshow(np.abs(Uz))
    axCh[1,0].set_title('zin field')
    axCh[1,1].imshow(np.abs(Udz))
    axCh[1,1].set_title ('propagated E')
    axCh[1,2].imshow(np.abs(Uref_z))
    axCh[1,2].set_title ('Uref_z')

    axCh[2,0].imshow(np.abs(Uz)**4)
    axCh[2,0].set_title('I^2 @ Zin')
    axCh[2,1,].imshow(np.abs(Udz)**4)
    axCh[2,1].set_title ('prop. I^2 @sample')
    axCh[2,2].imshow(np.abs(Uref_z)**4)
    axCh[2,2].set_title ('Iref_z^2 @sample')

    figCh.tight_layout()
    ts = time.time()
    stampo = str(ts).split('.')[1]
    
    fnome = 'TPEPropagation_'+ stampo+'.jpg'
    print ("Figure of TPE distributions saved in  ",path+'\\'+fnome)
    figCh.savefig(fnome)

#    show()   ## block=False)

    return 0
#########################################################################
def reloadAngle(foutN):
    df_r = pd.read_csv(foutN)
    Angolo = df_r.to_numpy()
    return Angolo
#########################################################################
def Indice_Nsxlayer(zsurf,zin,zfin,dz,Ns):
    ### zin< zsurf < zfin ==foc
    Nprop = int((zfin-zin)/dz)
    K1 = int((zfin-zsurf)/dz)
    K2 = Nprop - K1
    print (Nprop,K1,K2)
    INs = np.zeros((Nprop),dtype='int')
    #k = 0
    #for zd in np.arange(zin,zsurf,dz):
    for k in range(K2):
        INs[k] = 0
#        k = k +1     
    #for zd in np.arange(zsurf,zfin,dz):
    for k in range(K1):
        INs[k+K2] = Ns
#        k = k +1 
    return (INs) 
###############################################################################
def Plot_resultsOptimization( mainpath , numero , idx):
    os.chdir(mainpath)

    figC = figure(constrained_layout=True)

    gs = figC.add_gridspec(3, 3)

    axC00 = figC.add_subplot(gs[0, 0])
    axC01 = figC.add_subplot(gs[0, 1])
    axC02 = figC.add_subplot(gs[0, 2])
    axC10 = figC.add_subplot(gs[1, 0])
    axC11 = figC.add_subplot(gs[1, 1])
    #axC12 = figC.add_subplot(gs[1, 2])
    axC20 = figC.add_subplot(gs[2, 0])
    axC21 = figC.add_subplot(gs[2, 1])
    axC22 = figC.add_subplot(gs[1:, 2])

    figC.suptitle(' -- Tissue scattering effect -- trial:'+str(idx))

    imm = axC00.imshow(np.abs(Udz_0)**4)
    axC00.set_title('Real TPE spot ',size=8)
    colorbar(imm,fraction=0.046, pad=0.04)
    axC00.axis('off')

    axC01.imshow(np.abs(E_in))
    axC01.set_title('|E| initial, w= '+ str(round(win,2)),size=8)
    axC01.axis('off')
    
    axC02.imshow(np.abs(Udz))
    axC02.set_title(' |E_final|, w='+str(round(wfin_pert,2)),size=8)
    axC02.axis('off')
    
    im0=axC10.imshow(angle(C_fit[:,:,idx]))
    axC10.set_title(' +C_fit',size=8)
    colorbar(im0,ax=axC10,fraction=0.046, pad=0.04)
    axC10.axis('off')

     
    #im1=axC11.imshow(Angolo_in)
    #axC11.set_title(' input Phase',size=8)
    #colorbar(im1,ax=axC11,fraction=0.046, pad=0.04)
    #axC11.axis('off')
    

    im2 = axC11.imshow(angle(C_fit[:,:,idx]) + Angolo_in)
    axC11.set_title(' Total  Phase @ SLM',size=8)
    colorbar(im2,ax=axC11,fraction=0.046, pad=0.04)
    axC11.axis('off')

    iF = axC20.imshow(np.abs(imfin))
    colorbar(iF,ax=axC20,fraction=0.046, pad=0.04)
    axC20.set_title('TPE corr. spot, w ='+str(np.round(wF,2))+' [um]',size=8)
    axC20.axis('off')

    iR = axC21.imshow(np.abs(Uref_z)**4)
    axC21.set_title('TPE theor. spot, w ='+str(np.round(wF0,2))+' um',size=8)
    colorbar(iR,ax=axC21,fraction=0.046, pad=0.04)
    axC21.axis('off')

    m0 = 0
    m1 = iter
    steps = linspace(0,numero-1,numero)
    axC22.plot( steps[m0*N_modes:m1*N_modes]/N_modes , all_data[m0*N_modes:m1*N_modes] )
    axC22.yaxis.tick_right()
    axC22.set_title('from  '+str(m0)+' to '+str(m1),size=8)
    axC22.set_xlabel('iterations')
    axC22.set_ylabel('TPE signal')
    axC22.axis('on')
    #############################            SAVE THE Figure          #############################
    ts = time.time()
    stampo = str(ts).split('.')[1]
    foutFigC = mainpath + '\\propagation_' + stampo + '_iter_' + str(idx) + '.jpg'    ### Save best correction angle 
    figC.savefig(foutFigC)    

    return foutFigC
###################################################################################################
def choose_sample(sampletype,N,N0):
    if sampletype == 'layer':
        sample = np.ones((N,N)) #fluorescent plane
    elif sampletype == 'bead':
        sample = zeros((N,N)); sample[0,0] = 1;    #single beacon
    elif sampletype == 'sphere': 
        sample = Mask_Circle(N,N0)
    elif sampletype == 'Gauss': 
        sample = Mask_Gauss(N,N0)
    return (sample)
#############################################################################################################
def PrintOut_Pars(w0,FOV,wav,Ns,foc,zin,zfin,a,t0,N,NN,wGt_in, wGt_fin,Nprop,dz):
    print ('####################################################################################################')
    print ('### initial z is  ',foc-zin,' [um] and focal length is ',foc, ' [um]; final z=',round(foc-zfin,3),' [um]')
    print ('### scatterers radius=',a,'[um]; tmat=',t0,'angle(t0)=',round(np.angle(t0),2),' [red]; |t0| = ', round(np.abs(t0),2))
    print ('### Number of modes =',NN,'; pixels in the image',N)
    print ('###  initial theoretical  width =',round(wGt_in,2),' [um];  final  theroetical width =',round(wGt_fin,2), '[um]')
### defintion of the double FOV for the scattering matrices
    print ('### FOV=',xx.min(),' x ',xx.max(),' [um]')
#mex is the number of modes to exclude from the edge, MUCH better keep all of them
    print ('#######  I am computing the Scattering volume over ', Nprop,' layers of thickness ',dz,' um')
    print ('#######  total number of layers = ',Nprop)
    print ('#######  now computing ghe GScatt matrix once for all !!  ')
##########################################################  in this way, using Vscat3D,  we avoid to use and pass and work on list in subroutines.
    print ('###### I have computed the Vscat on ',Nprop,' layers and ', Vscat3D.shape[1],' beads. Gscat ')
    print ('###################################################################################################')
    print ('##     initial beam pars ')
    print ('##     w0 =  ',w0,' [um];  ratio w0/FOV: ', w0/FOV,' which should be equal to:xx =  ',xx.max(),' [um]')
    print ('##     zR =  ',np.pi*w0**2/wav,' [um]')
    print ('##     z_in =  ',zin,' [um];  z_fin= ',zfin, ' [um];  deltaz =',zfin-zin, ' [um]' )
    print ('##     dRI =  ',dRI,' Ns = ',Ns)
    print ('##     propagated beams\' width, init =  ',round(w_in,2),' final = ',round(w_fin,2),' ref final:',round(w_Rfin,2))
    print ('###################################################################################################')
#### visualization of the beam  
    return(0)
################################################################################
def Define_FOVpars():

    NN = 16 ## I tried also 8 ##  length of the SLM in pixels; the number of correctable modes is thus NN x NN
    N = 32 # number of the points in the image 
    N_modes = NN*NN

    DDx = 0.5 ### um
    FOV = DDx*N   ############## WARNING , FOV in um

    N2 = int(N/2)
    x = DDx* np.linspace(-N2,N2-1,N)
    y = DDx* np.linspace(-N2,N2-1,N)
    dx = x[1]-x[0]  ### pixel size in um
    xx,yy = np.meshgrid(x,y)

    return N,NN,N_modes,DDx,FOV,xx,yy

###########  these are the numerb of iterations for the computaton of the correctio phase matrix with the DHM
def Define_Samplepars(zin,zfin,zsurf,k0,dRI):
    iter       = 5 #no. of iterations, i.e. full mode cycles
    eta        = 100 #efficiency of 2-photon signal generation; vary e.g. between 1 and 100
    sampletype = 'Gauss' #sample can be a point source: "bead" or a 2D fluorescent plane: "layer" or "sphere" for a circular mask or Gauss for a gaussian
    dz         = 1 # z step in um
    RI         = 1.4
    a          = 1 ### um this is the radius of the scattering center
    Ns         = 20 ### numer of the scatterngi centers 
    t0         = Tmat(RI,dRI,a,k0)            ###### this is the T matrix of the single scatterer
    IndNs      = Indice_Nsxlayer(zsurf,zin,zfin,dz,Ns)   ##### these are the number of scattererrrs per layer
    
    return iter,eta,sampletype,dz,Ns,a,t0,IndNs
###################################################
def Define_Opticalpars():
#### optical parameters, all um and 1/um, and propoagation parameters 
    wav = 0.8 ### um
    k0 = 2*np.pi/wav
    w0  = 2 # um  THIS IS THE FINAL SPOT ON THE SAMPLE PLANE
    zR  = np.pi*w0**2/wav  ### in um
############ scattering centers 
    foc = 8000 # um, obj focal length 

    zin = foc - 32 #### start tissue    
    zfin = foc ##  0.999999 * foc   ### sample plane 
    zsurf = zin + (zfin-zin)*0.2  #### pupil zsurf > zin > zfin >= foc  ### this is for a later implementation of non homogenity

    return wav,k0,w0,zR,foc,zin,zfin,zsurf

###################################################################
####################### MAIN PART OF THE CODE   #########################
###################################################################

flagVerbose = 'y'
flagOutputVerb = 'y'

ts = time.time()
stampo = str(ts).split('.')[1]

mainpath = "C:\\Users\\G\\Downloads\\TissueScattering"+stampo

if not os.path.exists(mainpath): 
	os.makedirs(mainpath) 
os.chdir(mainpath)
path = os.getcwd()
print ("path is  ",path)

#%% user parameters
#method = "F-SHARP"  #choose either "DASH" or "F-SHARP"
method = "DASH"
########## spatial parameters

dRI = float(input('Delta Ref.Ind. ??'))

N,NN,N_modes,DDx,FOV,xx,yy                   = Define_FOVpars()
wav,k0,w0,zR,foc,zin,zfin,zsurf              = Define_Opticalpars()
iter,eta,sampletype,dz,Ns,a,t0, IndNs        = Define_Samplepars(zin,zfin,zsurf,k0,dRI)

wGt_in = widthG_theo(foc-zin,w0,zR)
wGt_fin = widthG_theo(foc-zfin,w0,zR)

mex = 0 
N_modes,M = Create_Mmatrices_absolute(N,NN,xx[0,:],DDx,FOV,mex)

################## THIS IS THE  TO GSCAT  : here the volume is created  ############################################
Gscat,Vscat3D = Gscatt_Volume(N,Ns,xx[0,:],zin,zfin,dz,DDx)   ## the output is a matrix Gscatt and a 3D matrix Vscat(Nprop,Ns,2), Vscat is not anymore a list
Nprop = Vscat3D.shape[0]

mw = int(N/2)
Uz = Gaussbeam(xx,yy,zin,k0,w0,foc) ##### this is the initial Gaussian beam
w_in = widthG_m(xx,yy,Uz,mw)

z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,Uz) ##### this is the propagated beam
w_fin = widthG_m(xx,yy,Udz,mw)

Uref_z = Gbeam = Gaussbeam(xx,yy,z,k0,w0,foc) #### this is the ideal Gaussian beam on the sample plane
w_Rfin = widthG_m(xx,yy,Uref_z,mw)

if (flagVerbose=='y'):
    PrintOut_Pars(w0,FOV,wav,Ns,foc,zin,zfin,a,t0,N,NN,wGt_in, wGt_fin,Nprop,dz)
    Plot_Fields(Uz,w_in,Udz,w_fin,Uref_z,w_Rfin, mainpath)   ####################  just plot the fields on figures 

    ####visualiztion of the Scattering volume

    if (flagOutputVerb == 'y'):
        dirnome = mainpath+"\\GScat"
        SaveAnimatedGif_Gscat(dirnome,Gscat)
        dirnome = mainpath+"\\VScat"
        Mat3DVolume = SaveAnimatedGif_Vscat(dirnome,Vscat3D)
        print ('... Mat3DVolume is now stored',Mat3DVolume.shape)
###########à computation  and visualization of the   beam propagated in the tissue
        print ('now compute the effect of propagation thorugh different parts of the volume')
        dirnome = mainpath+"\\IBEAM"
        SaveAnimatedGif_Ibeam(dirnome,Gscat)
################################################################################################

Mat3DVolume = Save_Vscat_matrix3D(Vscat3D) #### this is to create the 3D volume of the scatterers 
########## now proceed with the simulation and the recovery of the phase 
#########  define the type of sample: Gauss, bead, sphere or layer
N0 = int(N/16)

sample = choose_sample(sampletype,N,N0)

z = zin
E_in = Gaussbeam(xx,yy,z,k0,w0,foc)
w_in = widthG_m(xx,yy,E_in,int(N/2))
print ('######   initial width =',w_in,' [um]; w0 =',w0,'[um] ; initial theor width: ',widthG_theo(foc-z,w0,zR), '[um]')

##################### saving modes 
if (flagVerbose=='y'):
    flag_showModes = 6 ## input('Number of  modes to show in the  animated Gif [0 == no]?')
    if int(flag_showModes) != 0:
        print ('now save an animated gif on ' + flag_showModes +  ' the modes')
        dirnome = mainpath+"\\MODES"
        SaveAnimatedGif_Modes(dirnome,M,int(flag_showModes))
##### visualize the modes:
    if (flagOutputVerb == 'y'):
        FigM,axM = subplots(NN,NN)
        FigMm,axMm = subplots(NN,NN)
        kt = 0
        for h in range(NN):
            for k in range(NN):
                E_EP = np.exp(1j * M[:,:,kt]) 
                z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,E_EP*E_in) 
                axM[h,k].imshow(100*np.abs((Udz))**4,cmap='jet')
                axM[h,k].axis('off')
                axMm[h,k].imshow(np.exp(1j*M[:,:,kt]).real)
                axMm[h,k].axis('off')
                kt = kt + 1
        fnome = mainpath+"\\MODES\\modes_sample.jpg"
        FigM.savefig(fnome)
        fnome = mainpath+"\\MODES\\modes_SLM.jpg"
        FigMm.savefig(fnome)
### first visualize the effect of scattering
###########################################
trials = int(input('How many trails you want?'))
all_data = zeros([N_modes*iter, trials])

z,Udz_0 = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,E_in)    ## NEW DETAILED PROPAGATION as a reference 

### we have visualized the original effect
## test the new method
print ('####### w0:',w0,' [um]; xmax/w0:',xx.max()/w0,'\n #########  N=', N,'; FOV :',xx.max() - xx.min(),' [um]')

########## ask whether start from scratch or not. 
flag_s = 'n' # input('should I shift? ')
"""  
This flag is to choose the option to shift the volume by DAx and/or DAy
it produces a shifted Gscat saved in  Gscat_s and a volume saved in  Vscat3D_s
--> IT ALSO RESTART FROM A C matrix found by the routine VOLUME_SHIFT as C_0
"""
flag_r = 'n' # input('should I retry to fit the Gscat_s starting from a previous best fit angle?  ')
"""  
This flag is to choose the option to refit the  volume by DAx and/or DAy
it produces a shifted Gscat saved in  Gscat_s and a volume saved in  Vscat3D_s
"""
print ('####################################')
print ('###  the method is :',method)
print ('###  The sample type is :',sampletype)

if (flag_s =='n'):
    C_fit = np.zeros((N,N,trials),dtype='complex')
    print(' I am  initializing C_fit')
else: 
    print(' I am not initializing C_fit')

if (flag_r == 'y'):
    fout = input('angle file name? ')
    Angle_reloaded = reloadAngle(foutN)
    C_reloaded = np.exp(1j*Angle_reloaded)    
        
#### initialize the z 
z = zin
Nprop = int((zfin-zin)/dz)
print ('### zin =',zin,', zfin=',zfin, ', dz=',dz,'; Nprop=', Nprop)

##################   LOOP on the trials 
for idx in range(trials):     ##########à these are to compute the std
    #initializations
#    theta = array([0, 2*pi/3, 4*pi/3]) #reference phase values
#    f = 0.3 #energy fraction going into the testing M
    # END initializations

    E_in = Gaussbeam(xx,yy,zin,k0,w0,foc)
    Angolo_in = np.angle(E_in)   ###à this is the angle in input at the entrance pupil
    #### rapid test of propagation by layers
    win,wfin,wfin_pert, Udz = Test_propagation(E_in)   #### ECCOLO QUI !!
#    E_sample_tissue = np.copy(Udz)  ############## this is a copy  of the E field on the sample plane for later use
    # END initial conditions 
    
    I2ph = zeros((3))  ### initialize the himages
#    ampC = zeros(N_modes, dtype = "complex") #initializing mode correction amplitudes
#    C = zeros((N,N), dtype = "complex")   #initializing correction mask  HERE HERE HERE !! 
#    signals = zeros((iter, N_modes))      #initializing the matrix of signals
#################### digital holography 
    fase_casuale = 0.1 ## in radiants 
    Cmat,SigTPE = DigitalH_iter(method, fase_casuale, N, N_modes, iter, wfin)       ######THIS IS THE DIGITAL HOLOGRAPHY CORRECTION METHOD !!!

    print ('iteration  ended, I am updating the C_fit and all_data vectors')
    all_data[:,idx] = ravel(SigTPE)
    C_fit[:,:,idx] = np.copy(Cmat[:,:])

    ######################### SAVE THE ANGLE  #############################
    ts = time.time()
    stampo = str(ts).split('.')[1]
    foutC = mainpath + '\\Angle_fit_' + str(idx) + '_dRI' + str(dRI) + '_' + stampo + '.txt'    ### Save best correction angle 
    df = pd.DataFrame(np.angle(C_fit[:,:,idx]))   ###save only the angle
    df.to_csv(foutC,index=False)  ### THIS IS ESSENTIAL TO AVOID HAVING THE INDECES AND JUST THE CONTENT OF THE MATRIX 
                    ### YOU STILL HAVE THE HEADERS OF THE COLUMNS BUT IN READING THEY ARE NOT LOADED

################# now REFOCUS the beam
    E_SLM = exp( 1j*angle(C_fit[:,:,idx])) 

    z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,E_SLM*E_in) 

    imfin = np.abs(Udz**4)
    wF = widthG_m(xx,yy,Udz,int(N/8))
    wF0 = widthG_m(xx,yy,Uref_z,int(N/4))

    numero = int(all_data.shape[0])
    if (flagVerbose=='y'):
        print ('Total number of sampling of the otpimization:',numero)
############# visualization of the result and saving
    foutFigC = Plot_resultsOptimization(mainpath , numero , idx)
    print ('the output of the trial is stored in ',foutFigC)

    ##############################################################################à
#######################  COMPUTE THE FINGERPRINTS --- 2, 3 and 4 lobes 
############  two  and three lobes 
##############################################################################à
alfaM2 = 0.45
alfaM3 = 0.55
alfaM4 = 0.60
dalfa2 = 0.12
dalfa3 = 0.15
dalfa4 = 0.15
dirnome = mainpath
CorrectionAngle = angle(C_fit[:,:,0])

FingerP = Compute_fingerLobes(alfaM2, alfaM3,alfaM4,dalfa2,dalfa3,dalfa4,CorrectionAngle,dirnome)
    
