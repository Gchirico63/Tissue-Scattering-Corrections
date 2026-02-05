# -*- coding: utf-8 -*-
"""
Created on  May 2024

@author: Giberto Chirico
"""
""" 
this code propagates a complex Gaussian beam from z = zin to z = zfin 8the saple plnae at the focal length from the lens
propagation via Fresnel. 
To simulate the tissue scattering the volume is simulated as a set of Nprop layers of the size of the scattereres (a = dz typically 1 um)
The Modes are simulated as per Molly May, however with the rescrition on the OV due to the Fresnel propagation. They fit inside th 
FOV  on the sample plane    

THE FOLLOWING IS THE PREDEFINTION BLOCK
"""

#importing required packages

from numpy import * 
from matplotlib.pyplot import *
import random
from mpl_toolkits.mplot3d import Axes3D
import os 
import pandas as pd

#%% calculating plane-wave modes / definition of required functions
#####################  routines   ######################
"""
Gaussbem : computes a complex Gaussian beam
E_Gauss: simple real Gaussina mask
Mask_circle: circular mask
Mask_Gauss: Gaussina  mask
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

################################   this is a single real Gaussian mask  DEPRECATED TO DELETE ###################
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
"""    
def Create_Mmatrices_absolute(N,NN,x,dx,FOV,zin,zfin,dz,wav):
    #### here we do not shift the modes...  This is ok for the FFT propagation
    #### fro the Fresnel propagation they should be shifted. However..... 
    ## mex is the number of modes to exlcude from the edge
    N_modes = NN*NN   ### number of modes
    dx = x[1] - x[0]
    M = np.zeros((N, N, N_modes)) #initializing array of modes for the scanning with the SLM 
    fattore_scala = wav*(zfin-zin)/(np.pi)/dx/2./10.
    print ('## fattore di scala in Create_Mmatrices_absolute: ',fattore_scala)
#k = fft.fftfreq(NN, 1/NN)
    k = np.fft.fftfreq(x.size, dx)
#print (NN,1/NN, x.size,x[1]-x[0])

    Kx, Ky = np.meshgrid(k,k) # FT  coordinates
    #print (N,Kx.shape,k)
####### now create the scanning matrices M[N,N,NNxNN]
    mm = 0
    for m in range(0,NN):      
        for n in range(0,NN):            
            gx = -np.pi + (n+1)*2*np.pi/NN #grating vector in x
            gy = -np.pi + (m+1)*2*np.pi/NN   #grating vector in x
            print (m,n,' Dx/FOV, Dy/FOV :',fattore_scala * gx/ FOV, fattore_scala * gy/ FOV)

            M[:,:,mm] = np.resize((gx*Kx *FOV + gy*Ky*FOV)
                              , (N,N))
            M[:,:,mm] = M[:,:,mm] / fattore_scala   ##this is due to the FResnel propagation
            mm += 1
    return mm,M
""" 
def Create_Mmatrices_absolute_Fresnel(N,NN,xx,foc,wav,dz,FOV,alfa_reduction,flag_reshuffle):
    ##### reduction < 1 is to reduce the scanning field around the center
    ### dz = zfin - zin
    N_modes = NN*NN   ### number of modes
    M = np.zeros((N, N, N_modes)) #initializing array of modes for the scanning with the SLM 
    Mreshuffle = np.zeros((N, N, N_modes)) #initializing array of modes for the scanning with the SLM 
    Mode_rad = np.zeros(N_modes) ## radius span by the modes from the center
    dx = xx[0,1]-xx[0,0]
    k = np.fft.fftfreq(xx.shape[0], dx)
#print (NN,1/NN, x.size,x[1]-x[0])

    Kx, Ky = np.meshgrid(k,k) # FT  coordinates
    print ('size of Kx:',Kx.shape, 'N : ',N,'xx size:',xx.shape,' ; deltaK:',Kx[0,1]-Kx[0,0])
    #print (N,Kx.shape,k)
####### now create the scanning matrices M[N,N,NNxNN]
    mm = 0
    for m in range(0,NN):   
        for n in range(0,NN):            
#            gx = -np.pi + (n+1)*2*np.pi/NN #grating vector in x
            gx = -np.pi + (n)*2*np.pi/NN #grating vector in x
            gx = gx * alfa_reduction
 #           gy = -np.pi + (m+1)*2*np.pi/NN #grating vector in x
            gy = -np.pi + (m)*2*np.pi/NN #grating vector in x
            gy = gy* alfa_reduction
            M[:,:,mm] = np.resize((gx*Kx *FOV + gy*Ky*FOV)
                              , (N,N))
                            
            M[:,:,mm] =  np.fft.fftshift(M[:,:,mm])   #########  THIS IS BECAUSE WE PROPAGATE WITH FRESNEL
            
            Mx = gx*wav*dz/2/np.pi / dx
            My = gy*wav*dz/2/np.pi / dx
            Mode_rad[mm] = round(np.sqrt(Mx**2 + My**2),2)
            #print (m,n,mm,gx,gy,gx/np.pi,gy/np.pi)
            mm += 1
        #print ('Mode Radius[um]('+str(m)+'):',Mode_rad[m*NN:(m+1)*NN])
    
    print (mm, ' modes created')   

    if (flag_reshuffle == 'y'):
    ##à## now shuffle the modes
        InputNumbers = range(0,N_modes)
        Mnumbers = random.sample(InputNumbers, N_modes)
    #print(Mnumbers )
        for mm in range(N_modes):
            Mreshuffle[:,:,mm] = M[:,:,Mnumbers[mm]]
#    return mm,M,Mode_rad
        print ('-->  I am suffling the modes ')
        return mm,Mreshuffle,Mode_rad
    else: 
        return mm,M,Mode_rad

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
    NN2 = int(N/2)  ## half the size of the image
    NN2x2 = 2*NN2    ## half size of the doubled image for the G00 matrix
    NNx2 = 2*NN2x2   ### size of the doubled image for the G00 matrix


    z = zin
    for k in range  (Nprop):
        Gbeam_dz = ProgatorK(x,Uz,k0,-dz)
        Udz = Gbeam_dz  +  Uz*t0*GS_prop[:,:,k]    #beam propagated by dz
        Uref_z = Gbeam = Gaussbeam(xx,yy,z,k0,w0,foc)
        z= z + dz
        Uz = Udz

    return (z,Uz)
############################################################################################
############################################################################
def TPE_FREE_propagation(xx,zin,zfin,dz,k0,foc,Uz):

    """
    ################# this is the routine for the  FREE propagation of the field
    """
    Nprop = int ((zfin-zin)/dz)
    x = xx[0,:]
    z = zin
    for k in range  (Nprop):
        Gbeam_dz = ProgatorK(x,Uz,k0,-dz)
        Uz = Gbeam_dz    #beam propagated by dz
        z= z + dz
 
    return (z,Uz)
############################################################################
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
        Gbeam_dz = ProgatorK(x,Uz,k0,-dz)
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

    Nprop = int((zfin-zin)/dz)   # numer of slices

    Gscat = np.zeros((N,N,Nprop),dtype='complex')   ### initializaztion
    rr0 = np.sqrt((xx2)**2 + (yy2)**2 + dz**2)
    G0_r0 = np.exp(1j*k0*rr0)/(4*np.pi*rr0)  ### this is the twice matrix with the G0 wave
    
    Vscat = VScatters(Ns,x,zin,zfin,dz)  ## this is a LIST each contain csi[0:Ns,0-1], positions only 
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
#### NEED TO PUT HERE A VISUALIZATION OF A SPECIFIC LAYER FOR CROSS-CHECK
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


##################### SUB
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
    
    print (k2alfa,k0*k0)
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

################################################
####################à  Major routine!!   ##########################
#################### DIGITAL HOLOGRAPHY############################
################################################
def DigitalH_iter(E_in, method, N_modes,iter,wfin_ref):
    ### wfin_ref is the minimum size of the beam spot size
    I2ph = zeros((3))  ### initialize the himages
    a = zeros(N_modes, dtype = "complex") #initializing mode correction amplitudes
    C = zeros((N,N), dtype = "complex")   #initializing correction mask  HERE HERE HERE !! 
    
    for i in range(iter):
        GrandFields =  np.zeros((N,N,N_modes),dtype = 'complex')
        for m in range(N_modes): #mode-stepping loop   
            for p in range(size(theta)): #phase-stepping loop                  
                if method == "F-SHARP":
                    E_SLM = sqrt(f) * exp(1j*M[:,:,m] + 1j*theta[p]) + sqrt(1-f) * exp(1j*angle(C))   #F-SHARP overlaps two "real" beams 
                elif method == "DASH":
                    E_SLM = exp(1j * angle(sqrt(f) * exp(1j*M[:,:,m] + 1j*theta[p]) + sqrt(1-f) * exp(1j*angle(C)))) #in DASH, the two beams are created by a single phase-only SLM                
#I2ph[p] = TPEF(E_SLM, scat, sample) #get 2-photon signal   ###OLD MOLLY MAY METHOD
                z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,E_SLM*E_in)    ## NEW DETAILED PROPAGATION
                I2ph[p] = np.sum(np.abs(Udz*sample)**4)  #get 2-photon signal
            
            GrandFields[:,:,m] = Udz   ####this is the last theta dephasing  
                
            signals[i, m] = np.mean(I2ph) #mean signal over all phase steps
            a[m] = np.sum(sqrt(I2ph) * exp(+1j*theta)) / size(theta) #retrieving a = |a|*exp(1j*phi_m), we multiply with exp(+1j*theta) instead of exp(-1j*theta), because we want to directly calculate the correction phase )
                
            if method == "DASH":
                C += a[m] * exp(1j*M[:,:,m]) #for DASH, immediately update the correction mask
        
            if (m % 20 == 0):
                stat0 = Stat_C(C)
                print ('mode:',N_modes - m,';  iter:', iter-i, ', signal =',round(signals[i,:].mean(),2),np.round(stat0[0],2),np.round(stat0[1],2),np.round(stat0[2],2) )   
        
        if method == "F-SHARP":
            C = np.sum(a * exp(1j * M), 2) #for F-SHARP, a correction pattern is calculated after every full mode iteration

        stat0 = Stat_C(C)
        z_int,Udz_int = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,exp( 1j*angle(C))*E_in) 
        larghezza = widthG_m(xx,yy,Udz_int,int(N2/4.))
        print('iteration=',iter-i,' - signal:',round(signals[i,:].mean(),2),'RMS angle=', np.round(stat0[0],2),'angle_stat:',np.round(stat0[1],2),np.round(stat0[2],2),', width=', np.round(larghezza,2))
        display_modes_at_sample(GrandFields)
       # if (larghezza < wfin_ref):
       #     print ('iteration  stopped before maximum iteration,, width=',round(larghezza,2))
       #     break    
        print ('iteration  ended, I am updating the C_fit and all_data vectors')

    return C,signals
###############################################################################
def display_modes(N_modes,M):
    N = M.shape[0]
    numero1d_M = int(np.sqrt(N_modes))
    FigM,axM = subplots(numero1d_M,numero1d_M,figsize=(6,6))
    nm = 0
    for m in range(numero1d_M):
        for n in range(numero1d_M):
            axM[m,n].imshow(M[:,:,nm].real)
            axM[m,n].axis('off')
            nm = nm+1
    show()
    FigM.savefig('Modes_slm')
    return 0
###############################################################################
def display_modes_at_sample(M):
    N = M.shape[0]
    Nmodes = M.shape[2]

    numero1d_M = int(np.sqrt(Nmodes))
    
    FigM,axM = subplots(numero1d_M,numero1d_M,figsize=(6,6))
    nm = 0
    for m in range(numero1d_M):
        for n in range(numero1d_M):
            axM[m,n].imshow(np.abs(M[:,:,nm]))
            axM[m,n].axis('off')
            nm = nm+1
    show()
    FigM.savefig('Modes_at_sample')
    
    return 0
#################################################################################
########### propagate modes #####################################################
def propagate_modes(xx,zin,zfin,dz,k0,foc,M,E_in):
    Modes_at_sample = np.zeros(M.shape,dtype = 'complex')
    Nmodes = M.shape[2]
    numero1d_M = int(np.sqrt(Nmodes))
    nm = 0
    for m in range(numero1d_M):
        for n in range(numero1d_M):
            E_SLM = E_in * np.exp(1j*M[:,:,nm]) 
            z , Modes_at_sample[:,:,nm] = TPE_FREE_propagation(xx,zin,zfin,dz,k0,foc,E_SLM)
            nm = nm+1
    return Modes_at_sample 
    
###################################################################################
####################### MAIN PART OF THE CODE   ###################################
###################################################################################

#%% user parameters
directory_path = "C:\\Users\\G\\Downloads\\Letshope"
if not os.path.exists(directory_path):
    # Create the directory
    os.makedirs(directory_path)
os.chdir(directory_path)
path = os.getcwd()
print (path)

#method = "F-SHARP"  #choose either "DASH" or "F-SHARP"
method = "DASH"
########## spatial parameters
NN = 16 ##  length of the SLM in pixels; the number of correctable modes is thus NN x NN
N = 32 # number of the points in the image 

N_modes = NN*NN

DDx = 0.5 ### um

FOV = DDx*N   ############## WARNING , FOV in um

N2 = int(N/2)
x = DDx* np.linspace(-N2,N2-1,N)
y = DDx* np.linspace(-N2,N2-1,N)
dx = x[1]-x[0]  ### pixel size in um
xx,yy = np.meshgrid(x,y)
###########  these are the numerb of iterations for the computaton of the correctio phase matrix with the DHM
iter = 5 #no. of iterations, i.e. full mode cycles

eta = 100 #efficiency of 2-photon signal generation; vary e.g. between 1 and 100

sampletype = 'layer'  #sample can be a point source: "bead" or a 2D fluorescent plane: "layer" or "sphere" for a circular mask or Gauss for a gaussian

trials = 1 #run multiple trials to find standard deviation

all_data = zeros([N_modes*iter, trials])

#### optical parameters, all um and 1/um, and propoagation parameters 
wav = 0.8 ### um
k0 = 2*np.pi/wav

w0  = 2 # um  THIS IS THE FINAL SPOT ON THE SAMPLE PLANE
zR  = np.pi*w0**2/wav  ### in um
dz  = 1 # z step in um
RI  = 1.4
dRI = 0.1 ## default 
dRI = float(input('Delta Ref.Ind. ??'))
a   = 1 ### um this is the radius of the scattering center
Ns  = 20 ### numer of the scatterngi centers 
t0 = Tmat(RI,dRI,a,k0)            ###### this is the T matrix of the single scatterer
############ scattering centers 
#### this is the 2x FOV to compute the G0 at the center

NN2x2 = 2*N2    ### do I need it? for the moment yes but can be fixed
NNx2 = 2*NN2x2   ### in pixels 
## DDx = 0.5    #### in um, defined also above 
x2 = DDx* np.linspace(-NN2x2,NN2x2-1,NNx2)
y2 = DDx* np.linspace(-NN2x2,NN2x2-1,NNx2)

xx2,yy2 = np.meshgrid(x2,y2)

foc = 8000 # um, obj focal length 
zin = 0.996 * foc #### pupil
zfin = 0.999999 * foc   ### sample plane 
DeltaZ = zfin - zin
# COMPUTE Modes 
# N_modes,M = Create_Mmatrices_absolute(N,NN,x,dx,FOV,zin,zfin,dz,wav)
fattore_bordo = 0.9 *DDx * FOV /DeltaZ / wav
RiskFactor = wav * DeltaZ * fattore_bordo /(DDx *FOV) 
print ('Nprop = ', int((zfin-zin)/dz), 'Risk factor [<1]= ',RiskFactor)

flag_reshuffle         = 'n'
N_modes,M ,Mradius = Create_Mmatrices_absolute_Fresnel(N,NN,xx,foc,wav,dz,FOV,fattore_bordo,flag_reshuffle)

print ('#######################################################')
print ('### number of scatterer is : ',Ns)
print ('### initial z is  ',foc-zin,' and focal length is ',foc, 'final z=',foc-zfin)
print ('### scatterers radius=',a,'[um]; tmat=',t0,'angle(t0)=',np.angle(t0),'|t0| = ', np.abs(t0))
wGt_in = widthG_theo(foc-zin,w0,zR)
wGt_fin = widthG_theo(foc-zfin,w0,zR)
print ('###  initial theoretical  width =',round(wGt_in,2),';  final  theroetical width =',round(wGt_fin,2))

### defintion of the double FOV for the scattering matrices
print ('FOV=',xx.min(),' x ',xx.max(),' [um]')

#### check  free propagation in non scattering media 
###########  now compute the scattering volume 

Vscat = VScatters(Ns,x,zin,zfin,dz)
"""  
## Vscat  is a list of Nprop elements, each is a 2D matrix for a layer: it is a first computation as an initaizliazion over the 1FOV matrix
"""
Nprop = len(Vscat)
print ('#######  I am computing the Scattering volume over ', Nprop,' layers of thickness ',dz,' um')
print ('#######  total number of layers = ',Nprop)
print ('#######  now computing ghe GScatt matrix once for all !!  ')
################## THIS IS THE FIRST CALL TO GSCAT   ############################################
Gscat,Vscat3D = Gscatt_Volume(N,Ns,x,zin,zfin,dz,DDx)   ## the output is a matrix Gscatt and a 3D matrix Vscat(Nprop,Ns,2), Vscat is not anymore a list
##########################################################  in this way, using Vscat3D,  we avoid to use and pass and work on list in subroutines.

print ('--->> I have computed the Vscat on ',len(Vscat),' layers and ', Vscat[0].shape[0],' beads. Gscat with shape=', Gscat.shape)

#### visualization of the beam  
mw = N2
Uz = Gaussbeam(xx,yy,zin,k0,w0,foc)
w_in = widthG_m(xx,yy,Uz,mw)

z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,Uz)
print ('####  The beam is now propagated until :',round(z,2),', which is a fraction ', z/foc)
w_fin = widthG_m(xx,yy,Udz,mw)

Uref_z = Gbeam = Gaussbeam(xx,yy,z,k0,w0,foc)
w_Rfin = widthG_m(xx,yy,Uref_z,mw)

figCh, axCh = subplots(1,3,figsize=(10,3))
axCh[0].plot(x,np.abs(Uz)[:,N2])
axCh[0].set_title('Initial U')
axCh[0].text(0,0.2,'w = '+str(np.round(w_in,2))+' um')
axCh[0].set_xlabel(' x [um]')

axCh[1].plot(x,np.abs(Udz)[:,N2])
axCh[1].set_title('propagat U')
axCh[1].text(0.5,0.2,'w = '+str(np.round(w_fin,2))+' um')
axCh[1].set_xlabel(' x [um]')

axCh[2].plot(x,np.abs(Uref_z)[:,N2])
axCh[2].set_title('theor. U')
axCh[2].text(0,0.5,'w = '+str(np.round(w_Rfin,2))+' um')
axCh[2].set_xlabel(' x [um]')
show()

print ('#########################################################')
print ('##     initial beam pars ')
print ('##     w0 =  ',w0,' [um];  ratio w0/FOV: ', w0/FOV)
print ('##     zR =  ',np.pi*w0**2/wav,' [um]')
print ('##     xx =  ',xx.max(),' [um]')
print ('##     FOV =  ',xx.max()-xx.min(),' [um]')
print ('##     z_in =  ',zin,' [um];  z_fin= ',zfin, ' [um];  deltaz =',zfin-zin, ' [um]' )
print ('##     dRI =  ',dRI,' Ns = ',Ns)
print ('#########################################################')
print ('##     width, init =  ',w_in,' final = ',w_fin,' ref final:',w_Rfin)


figU, axU = subplots(2,3, figsize=(9, 7)) 
figU.suptitle('U propagation ') 
axU[0,0].imshow(np.abs(Uz))
axU[0,0].set_title('zin field')
axU[0,1].imshow(np.abs(Udz))
axU[0,1].set_title ('propagated E')
axU[0,2].imshow(np.abs(Uref_z))
axU[0,2].set_title ('Uref_z')

axU[1,0].imshow(np.abs(Uz)**4)
axU[1,0].set_title('zin I^2')
axU[1,1,].imshow(np.abs(Udz)**4)
axU[1,1].set_title ('propagated I^2')
axU[1,2].imshow(np.abs(Uref_z)**4)
axU[1,2].set_title ('Iref_z ^2')
print (Uz.shape,Udz.shape)
show()

figU.tight_layout()

####visualiztion of the Scattering volume

flag = input('do you want to visualize the Gscat ? ')
if (flag == 'y'):
    dirnome = "C:\\Users\\G\\Downloads\\GScat"
    if not os.path.exists(dirnome): 
	        os.makedirs(dirnome) 
    os.chdir(dirnome)
    path = os.getcwd()
    print ('#######  total number of images = ',Gscat.shape[2])

    figG, ax = subplots(1,figsize=(3,3))
#ia = ax.imshow(np.angle(Gscat[:,:,k]))
#plt.colorbar(ia)

    for k in range(Gscat.shape[2]):
        im2 = ax.contourf(xx,yy,np.abs(t0*Gscat[:,:,k]))
#        colorbar(im2,fraction=0.046, pad=0.04)
        ax.set_title('magnitude of Gscat['+str(k)+']')
        fname = 'layer' + str(k)+'.jpg'
        print ('saving in ',fname)
        figG.savefig(fname)

    Create_animatedGif(dirnome, Gscat.shape[2]  )

###########à computation  and visualization of the propagated  beam
dirnome = "C:\\Users\\G\\Downloads\\IBEAM"
if not os.path.exists(dirnome): 
	    os.makedirs(dirnome) 
os.chdir(dirnome)

path = os.getcwd()

print ('now compute the effect of propagation thorugh different parts of the volume')
print ('save the images in ',path)
flag = input('Shall compute and  visualize the effect of propagation in the Volume ? ')
if (flag == 'y'):
    fprefix = 'Ibeam'
    stepImages = 1
    for xshift0 in np.arange(-3,4,stepImages):
        print ('xshift = ',xshift0)
        G1 =  np.roll(Gscat,+xshift0,axis=0)
        Uz = Gaussbeam(xx,yy,zin,k0,w0,foc)
        z, Ib = TPE_propagation_xsection(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,G1,N,Uz)
#### Ib is a [Nprop, N] matrix of intensities
        figI,axI = subplots(2,1,figsize=(6,4), dpi=100, height_ratios=[1, 2])
        my_cmap = matplotlib.cm.get_cmap('jet')
        axI[1].imshow(np.roll(Ib,+xshift0,axis=1),cmap = my_cmap,aspect='auto')
        axI[1].axis('off')
        axI[0].plot(x,np.roll(Ib[Nprop-1,:],xshift0,axis=0))
        axI[0].set_xlabel('x [um]')
        axI[0].xaxis.set_label_position('top')
        axI[0].xaxis.tick_top()
        tight_layout() 
        fname = fprefix+str(xshift0)+'.jpg'
        print ('saving in ',fname)
        figI.savefig(fname)

    Create_animatedGif("C:\\Users\\G\\Downloads\\IBEAM",dRI)


########## now proceed with the simulation and the recovery of the phase 
#########  define the type of sample: Gauss, bead, sphere or layer
print ('sample type is :',sampletype)
N0 = int(N/16)

if sampletype == 'layer':
    sample = np.ones((N,N)) #fluorescent plane
elif sampletype == 'bead':
    sample = zeros((N,N)); sample[0,0] = 1;    #single beacon
elif sampletype == 'sphere': 
    sample = Mask_Circle(N,N0)
elif sampletype == 'Gauss': 
    sample = Mask_Gauss(N,N0)

E_in = Gaussbeam(xx,yy,zin,k0,w0,foc)
w_in = widthG_m(xx,yy,E_in,N2)

#############   display Modes   ########################################à
display_modes(N_modes,M)
M_at_sample = propagate_modes(xx,zin,zfin,dz,k0,foc,M,E_in)
display_modes_at_sample(M_at_sample)

print ('######   init width =',w_in,'; w0=',w0,'theo: ',widthG_theo(foc-z,w0,zR), '[um]')

### first visualize the effect of scattering

figC,axC  = subplots(1,3,figsize=(9,3))
z,Udz_0 = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,E_in)    ## NEW DETAILED PROPAGATION
imm = axC[0].imshow(np.abs(Udz_0)**4)
axC[0].set_title('Real TPE spot ',size=8)
colorbar(imm,fraction=0.046, pad=0.04)
figC.suptitle('Tissue scattering effect')

### we have visualized the original effect
## test the new method
print ('####### Choice of the sample:Gauss, bead, sphere or layer' )
print ('####### sample type=',sampletype,'w0:',w0,' [um]; xmax/w0:',xx.max()/w0,'\n #########  N=', N,'; FOV :',xx.max() - xx.min(),' [um]')

""" 
This is THE --> Main algorithm 
MAIN ROUTINE TO FITTTTTTT
with the possibility also to shift
"""
########## ask whether start from sccratch or not. 
flag_s = input('should I shift? ')
"""  
This flag is to choose the option to shift the volume by DAx and/or DAy
it produces a shifted Gscat saved in  Gscat_s and a volume saved in  Vscat3D_s
--> IT ALSO RESTART FROM A C matrix found by the routine VOLUME_SHIFT as C_0

"""
flag_r = input('should I retry to fit the Gscat_s starting with C_fitV? ')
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

Mx,My,nummodes = M.shape
MRes = zeros((Mx,My,trials),dtype='float')
    
###########################################
print ('### number  of  trials =',trials)
print ('### number  of  iteration per trial =',iter)

#### initialize the z 

z = zin
Nprop = int((zfin-zin)/dz)
print ('### zin =',zin,', zfin=',zfin, ', dz=',dz,'; Nprop=', Nprop)


for idx in range(trials):     ##########à these are to compute the std
    theta = array([0, 2*pi/3, 4*pi/3]) #reference phase values
    f = 0.3 #energy fraction going into the testing M
    
    #initializations
    E_in = Gaussbeam(xx,yy,z,k0,w0,foc)
    Angolo_in = np.angle(E_in)   ###à this is the angle in input at the entrance pupil

    #### rapid test of propagation by layers
    print ('#### rapid test of propagation by layers')
    Uz = E_in
    win = widthG_m(xx,yy,E_in,N2)
    for k in range  (Nprop):    ########propagation stepwise IN VACUUM
        Gbeam_dz = ProgatorK(x,Uz,k0,-dz)
        Uz = Gbeam_dz
    mw = N2
    wfin = widthG_m(xx,yy,Uz,mw)   ###this is the  reference width

    ###############propagation stepwise IN TISSUE 
    z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,E_in)
    wfin_pert = widthG_m(xx,yy,Udz,mw)
    print (' --> w_in=',round(win,2),';  wfin_unpert =',round(wfin,2),'; wfin_pert =',round(wfin_pert,2))
     
    I2ph = zeros((3))  ### initialize the himages
    a = zeros(N_modes, dtype = "complex") #initializing mode correction amplitudes
    C = zeros((N,N), dtype = "complex")   #initializing correction mask  HERE HERE HERE !! 
    signals = zeros((iter, N_modes))      #initializing the matrix of signals
    
    axC[1].imshow(np.abs(E_in))
    axC[1].set_title('|E| initial, w= '+ str(round(win,2)),size=8)
    axC[2].imshow(np.abs(Udz))
    axC[2].set_title(' |E_final|, w='+str(round(wfin_pert,2)),size=8)

    E_sample_tissue = np.copy(Udz)  ############## this is a copy  of the E field on the sample plane for later use
    
#### END prova 

    Cmat,SigTPE = DigitalH_iter(E_in,method, N_modes,iter,wfin)       ######   THIS IS IT !!!
        
    all_data[:,idx] = ravel(SigTPE)
    figure()
    plot(SigTPE,'o')

    C_fit[:,:,idx] = np.copy(Cmat[:,:])

############# visualization of the result and saving

    fig, axs = subplots(2, 3,figsize=(10,8))

    im0=axs[0,0].imshow(angle(-C_fit[:,:,idx]))
    axs[0,0].set_title(' -C_fit',size=8)
    colorbar(im0,ax=axs[0,0],fraction=0.046, pad=0.04)
    axs[0,0].axis('off')

    im1=axs[0,1].imshow(Angolo_in)
    axs[0,1].set_title(' input Phase',size=8)
    colorbar(im1,ax=axs[0,1],fraction=0.046, pad=0.04)
    axs[0,1].axis('off')

    im2=axs[0,2].imshow(angle(C_fit[:,:,idx]) + Angolo_in)
    axs[0,2].set_title(' Corrected SLM Phase',size=8)
    colorbar(im1,ax=axs[0,2],fraction=0.046, pad=0.04)
    axs[0,2].axis('off')
################# now refocus the beam
    E_SLM = exp( 1j*angle(C_fit[:,:,idx])) 

    z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,E_SLM*E_in) 

    imfin = np.abs(Udz**4)
    iF = axs[1,0].imshow(np.abs(imfin))
    colorbar(iF,ax=axs[1,0],fraction=0.046, pad=0.04)
    wF = widthG_m(xx,yy,Udz,int(N2/4.))
    axs[1,0].set_title('TPE refocused-spot, w ='+str(np.round(wF,2))+' [um]')
    axs[1,0].axis('off')

    wF0 = widthG_m(xx,yy,Uref_z,int(N2/2))
    iR = axs[1,1].imshow(np.abs(Uref_z)**4)
    axs[1,1].set_title('TPE Unpert.spot, w ='+str(np.round(wF0,2))+' um')
    colorbar(iR,ax=axs[1,1],fraction=0.046, pad=0.04)
    axs[1,1].axis('off')

    numero = int(all_data.shape[0])
    print ('Total number of sampling of the otpimization:',numero)
    print ('shape:',all_data.shape, numero/N_modes)
    media =zeros((numero)) 
    dev =  zeros((numero)) 
    steps = linspace(0,numero-1,numero)

    m0 = 0
    m1 = iter
    axs[1,2].plot(steps[m0*N_modes:m1*N_modes]/N_modes, all_data[m0*N_modes:m1*N_modes])
    axs[1,2].set_title('from  '+str(m0)+' to '+str(m1))
    axs[1,2].set_xlabel('iterations')
    axs[1,2].set_ylabel('TPE signal')
    axs[1,2].axis('on')

    show()


#######################  COMPUTE THE FINGERPRINTS
 
alfaM = 0.4
dalfa = 0.2
Nalfa = 0
for alfax in np.arange(-alfaM,alfaM,dalfa):
    Nalfa = Nalfa +1 

FigFing,axFing = subplots(3,Nalfa)

Gbeam0 = E_in   #### Gaussbeam(xx,yy,z,k0,w0,foc)

FingerP = np.zeros((Nalfa,3,Gbeam0.shape[0],Gbeam0.shape[1]),dtype = 'complex')

Nalfa = 0
axFing[0,0].text(-0.1, 1.1, 'Entrance pupil', transform=axFing[0,0].transAxes, 
        size=8, weight='bold')

axFing[1,0].text(-0.1, 1.1, 'Sample plane', transform=axFing[1,0].transAxes, 
        size=8, weight='bold')

axFing[2,0].text(-0.1, 1.1, 'corrected?', transform=axFing[2,0].transAxes, 
        size=8, weight='bold')

for alfax in np.arange(-alfaM,alfaM,dalfa):
    alfay = np.sqrt(alfaM**2 - alfax**2)
    print (alfax,alfay)
    
    GbeamT = Gbeam0*np.exp(1j*xx*alfax+1j*yy*alfay) + Gbeam0*np.exp(-1j*xx*alfax-1j*yy*alfay)
    FingerP[Nalfa,0,:,:]  = GbeamT
    
    z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,GbeamT) 

    FingerP[Nalfa,1,:,:]  = Udz
    axFing[0,Nalfa].imshow(np.abs(GbeamT))
    axFing[0,Nalfa].axis('off')
    axFing[1,Nalfa].imshow(np.abs(Udz))
    axFing[1,Nalfa].axis('off')

    GbeamT = GbeamT * exp( 1j*angle(C_fit[:,:,idx]))

    z,Udz = TPE_propagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Ns,t0,Gscat,N,GbeamT) 

    FingerP[Nalfa,2,:,:]  = Udz
    axFing[2,Nalfa].imshow(np.abs(Udz))
    axFing[2,Nalfa].axis('off')
        
    
    Nalfa = Nalfa + 1

show()
