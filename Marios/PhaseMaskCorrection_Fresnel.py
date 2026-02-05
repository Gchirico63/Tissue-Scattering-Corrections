import numpy as np 
import  matplotlib.pyplot as plt 
import matplotlib.patches as patches
import random
from PIL import Image
import glob
import os 
#################################################################################### 
"""   
This is the code to implemnt the correction of the tissue scattering on a beam that is converging towards the plane 
    at z = zfin, starting from z = zin. 
    The propagation is performed by a single step dz = zfin - zin
    The beam on the SLM is Complex Gaussian
    The Modes are the MollyMay modes equspaced and limited on the field of view. 
    The orverall FPV is chosen to contain the wwhole beam at the SLM pupil (actualy the z = son that may not be the SLM pupil). 
"""

def EvaluateSN(IntCorr, IntCrude,m0=10,m1=10):
    print (IntCrude.argmax(),IntCrude.shape[0],int(IntCrude.argmax()/IntCrude.shape[0]),(IntCrude.argmax()/IntCrude.shape[0]-int(IntCrude.argmax()/IntCrude.shape[0]))*IntCrude.shape[0])
    I0= IntCrude.argmax()
    In = IntCrude.shape[0]
    Ir = int(IntCrude.argmax()/IntCrude.shape[0])
    Ic =int( (IntCrude.argmax()/IntCrude.shape[0]-int(IntCrude.argmax()/IntCrude.shape[0]))*IntCrude.shape[0])
    bck0M = 1e6*IntCrude[Ir-m0:Ir-m1,Ic-m0:Ic-m1]**4
    S0 = 1e6*IntCrude[Ir,Ic]**4
    N0 = bck0M.mean()

    #print (IntCorr.argmax(),IntCorr.shape[0],int(IntCorr.argmax()/IntCorr.shape[0]),(IntCorr.argmax()/IntCorr.shape[0]-int(IntCorr.argmax()/IntCorr.shape[0]))*IntCorr.shape[0])
    I0= IntCorr.argmax()
    In = IntCorr.shape[0]
    Ir = int(IntCorr.argmax()/IntCorr.shape[0])
    Ic =int( (IntCorr.argmax()/IntCorr.shape[0]-int(IntCorr.argmax()/IntCorr.shape[0]))*IntCorr.shape[0])
    print (I0,In,Ir,Ic)
    bckcM = 1e6*IntCorr[Ir+10:Ir+30,Ic+10:Ic+30]**4
    S1 = 1e6*IntCorr[Ir,Ic]**4
    N1 = bckcM.mean()
    return (S0,N0,S1,N1)

############################################################
def CenterCorrectedMatrix(xx,yy,Nk_modes,IntCorr,Modes,C,wav,foc):
    """
    to find the displacement of the correctedspot from the center and correct for it
    mmax is the number of the mode that shift the corrected spot to the center.   
    """
    Gbeam = Gauss(xx,yy,1500)
    superp = np.zeros(Nk_modes)
    M0 = 256*(IntCorr-IntCorr.min())/(IntCorr.max()-IntCorr.min())
    
    plt.figure(figsize=(3,3))
    for m in range (Nk_modes):
        xprime,Int_M = PropFFT(xx,Gbeam*np.exp(1j*Modes[:,:,m]),wav,foc)
        Int_M = 256*(Int_M-IntCorr.min())/(Int_M.max()-Int_M.min())
        s =  M0*Int_M
        superp[m] = s.max()
    plt.plot(superp,'o-')

    mmax = int(superp.argmax())
    return mmax
############################################################

def GeneratePhaseSharpModes(k,M,E_in):
    E_1 = np.exp(1j*M[:,:,k])
    E_2 = E_in            #in DASH, the two beams are created by a single phase-only SLM

    Phase_Sharp = np.angle(Sharp_2_SLM(E_2,E_1))
    P1 = np.angle(E_1)
    P2 = np.angle(E_2)
    
    F,A = plt.subplots(1,3,figsize=(9,4))
    A[0].imshow(Phase_Sharp)
    A[1].imshow(P1)
    A[2].imshow(P2)
    plt.show()
    return Phase_Sharp
############################################################
def Sharp_2_SLM(E1,E2):
    N = E1.shape[0]
    E_out = E1
    for i in np.arange(0,N,2):
        for j in np.arange(0,N,2):
            E_out[i,j] = E2[i,j]
    return E_out
###########################################################à
def Gauss(xx,yy,width):
    xm,ym = xx.mean(),yy.mean()
    rr = (xx-xm)**2 + (yy-ym)**2
    return np.exp(-rr/width**2)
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
 ##################################################################à
def PlotModes_Fresnel(NN,M,xx,yy,Beam,zin,zfin,dz,DDx,k0,wav,foc,weight_central):
    
    factor = weight_central
    FigM,axM   = plt.subplots(NN,NN+1,figsize=(10,10))
    FigM.suptitle('Solo Modes@sample')

    FigMm,axMm = plt.subplots(NN,NN,figsize=(10,10))
    FigMm.suptitle('Modes@SLM')

    FigMh,axMh = plt.subplots(NN,NN,figsize=(10,10))
    FigMh.suptitle('Holog superp - SHARP')

    FigMhS,axMhS = plt.subplots(NN,NN,figsize=(10,10))
    FigMhS.suptitle('Holog superp - DASH')
    
    N = xx.shape[0]
    center_coordinates = (int(N/2),int(N/2))

    ##### visualize the PROPAGATED MODES through the tissue 
    kt = 0
    BSUM = np.zeros(Beam.shape)
        
    for h in range(NN):
        print (h,kt)
        ASUM = np.zeros(Beam.shape)
        for k in range(NN):
            #print (h,k,kt,radius, Mode_R[kt])  ### PLOT THE CRICLE OF THE EXTENSION 

            E_mode = Beam * np.exp(1j * M[:,:,kt]) 
            zoutL, Uprop = Fresnel_FREEpropagation(xx,yy,zin,zfin,dz,DDx,k0,foc,E_mode)
            axM[h,k].imshow((np.abs(Uprop)**2),cmap='hot')
            axM[h,k].axis('off')
            ASUM = ASUM + (np.abs(Uprop)**2)

            axMm[h,k].imshow(np.exp(1j*M[:,:,kt]).real)
            axMm[h,k].axis('off')
### simulate the superposition with th SHARP algorithm            
            E_SLM        = np.sqrt(1-factor) * np.exp(1j*M[:,:,kt] )*Beam + np.sqrt(factor)*Beam #in DASH, the two beams are created by a single phase-only SLM
            zoutL, Uprop = Fresnel_FREEpropagation(xx,yy,zin,zfin,dz,DDx,k0,foc,E_SLM)
            
            axMh[h,k].imshow(1000*(np.abs(Uprop)**2),cmap='hot')
            axMh[h,k].axis('off')

## simulate the superposition with th DASH  algorithm  
            #Phase = np.angle( np.sqrt(1-factor) * np.exp(1j*M[:,:,kt] )*Beam + np.sqrt(factor)*Beam )           
            Phase = np.angle( np.sqrt(1-factor) * np.exp(1j*M[:,:,kt] ) + np.sqrt(factor) )           
            E_SLM = Beam* np.exp(1j * Phase) #in SHARP, the two beams are created by a single phase-only SLM
                ### essential to multiply by E_g
#            xprime,Int_H = PropFFT(xx,E_SLM,wav,foc)
            zoutL, Uprop = Fresnel_FREEpropagation(xx,yy,zin,zfin,dz,DDx,k0,foc,E_SLM)
            axMhS[h,k].imshow(1000*(np.abs(Uprop)**2),cmap='hot')
            axMhS[h,k].axis('off')

            kt = kt + 1
        axM[h,NN].imshow(ASUM,cmap='jet')
        BSUM = BSUM + ASUM 
    plt.figure('ALL')
    plt.contour(xx,yy,BSUM , cmap = 'hot')
    
    plt.show()
    return 1

############################################################
def PlotModes(NN,M,xx,E_g,wav,foc,dx_sample,factor,Mode_R):
    print (NN)
    FigM,axM   = plt.subplots(NN,NN+1,figsize=(10,10))
    FigM.suptitle('Solo Modes@sample')
    FigMm,axMm = plt.subplots(NN,NN,figsize=(10,10))
    FigMm.suptitle('Modes@SLM')
    FigMh,axMh = plt.subplots(NN,NN,figsize=(10,10))
    FigMh.suptitle('Holog superp - SHARP')
    FigMhS,axMhS = plt.subplots(NN,NN,figsize=(10,10))
    FigMhS.suptitle('Holog superp - DASH')
    N = xx.shape[0]
    center_coordinates = (int(N/2),int(N/2))
    ##### visualize the PROPAGATED MODES through the tissue 
    kt = 0
    for h in range(NN):
        #print (h,kt)
        plt.figure('ausm')
        ASUM = np.zeros(E_mode.shape)
        for k in range(NN):
            radius = int(np.sqrt(2)*Mode_R[kt] / dx_sample) 
            #print (h,k,kt,radius, Mode_R[kt])  ### PLOT THE CRICLE OF THE EXTENSION 
            circle = patches.Circle(center_coordinates, radius, linewidth=1, edgecolor='g', facecolor='none',linestyle='--')

            E_mode = E_g * np.exp(1j * M[:,:,kt]) 
            xprime,Int_mode = PropFFT(xx,E_mode,wav,foc)
            axM[h,k].imshow((Int_mode),cmap='hot')
            ASUM = ASUM + Int_mode
# Add the circle patch to the plot
            axM[h,k].add_patch(circle)

            axM[h,k].axis('off')
            axMm[h,k].imshow(np.exp(1j*M[:,:,kt]).real)
#            axMm[h,k].imshow(M[:,:,kt])
            axMm[h,k].axis('off')
### simulate the superposition with th SHARP algorithm            
            E_SLM = np.sqrt(1-factor) * np.exp(1j*M[:,:,kt] )*E_g + np.sqrt(factor)*E_g #in DASH, the two beams are created by a single phase-only SLM
            xprime,Int_H = PropFFT(xx,E_SLM,wav,foc)
            axMh[h,k].imshow(1000*(Int_H),cmap='hot')
            axMh[h,k].axis('off')
## simulate the superposition with th DASH  algorithm  
            Phase = np.angle( np.sqrt(1-factor) * np.exp(1j*M[:,:,kt] )*E_g + np.sqrt(factor)*E_g )           
            E_SLM = E_g * np.exp(1j * Phase) #in SHARP, the two beams are created by a single phase-only SLM
                ### essential to multiply by E_g
            xprime,Int_H = PropFFT(xx,E_SLM,wav,foc)
            axMhS[h,k].imshow(1000*(Int_H),cmap='hot')
            axMhS[h,k].axis('off')

            kt = kt + 1
        axM[h,NN].imshow(ASUM,cmap='jet')
    
    return 1

################# create  THE MODES!!!!  ###############################
################  FFT propagation        ###############################
def Create_Mmatrices_absolute(N,NN,xx,foc,wav,FOV,alfa_reduction,flag_reshuffle):
    ##### reduction < 1 is to reduce the scanning field around the center
    N_modes = NN*NN   ### number of modes
    M = np.zeros((N, N, N_modes)) #initializing array of modes for the scanning with the SLM 
    Mreshuffle = np.zeros((N, N, N_modes)) #initializing array of modes for the scanning with the SLM 
    Mode_rad = np.zeros(N_modes) ## radius span by the modes from the center
    dx = xx[0,1]-xx[0,0]
    k = np.fft.fftfreq(xx.shape[0], dx)
#print (NN,1/NN, x.size,x[1]-x[0])

    Kx, Ky = np.meshgrid(k,k) # FT  coordinates
    #print (N,Kx.shape,k)
####### now create the scanning matrices M[N,N,NNxNN]
    mm = 0
    for m in range(0,NN):   
        print (m)   
        for n in range(0,NN):            
            gx = -np.pi + (n+1)*2*np.pi/NN #grating vector in x
            gx = gx * alfa_reduction
            gy = -np.pi + (m+1)*2*np.pi/NN #grating vector in x
            gy = gy* alfa_reduction
            M[:,:,mm] = np.resize((gx*Kx *FOV + gy*Ky*FOV)
                              , (N,N))
                            
 #            M[:,:,mm] =  np.fft.fftshift(M[:,:,mm])   ######### NONNNNNNNNNNNNNNNNNNNNNNNNNOIPORTANT CHANGE 30 MAY 2024
            Mx = gx*foc*wav/2/np.pi * alfa_reduction / dx
            My = gy*foc*wav/2/np.pi * alfa_reduction / dx
            Mode_rad[mm] = round(np.sqrt(2)*np.sqrt(Mx**2 + My**2),2)
            mm += 1
        #print ('Mode Radius[um]('+str(m)+'):',Mode_rad[m*NN:(m+1)*NN])
    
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
##################################################################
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
############################## propagate FFt  ####################
def PropFFT(xx,E_slm,wav,foc):
    N = xx.shape[0]
    E_sample = np.fft.fft2(E_slm)/N
    Intens   = np.fft.fftshift(np.abs(E_sample)**2)
    freq     = np.fft.fftfreq(xx.shape[0],xx[0,1]-xx[0,0])
    xprime   = np.fft.fftshift(wav * foc * freq)
    return xprime, Intens
##############  Fresnel propagation ##############################
   ############################################################################
def Fresnel_FREEpropagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Uz):

    """ ################# this is the routine for the propagation of the field in vacuum
    xx,yy: coordinates
    zin = initial z coordinate along the optical axis
    zfin = final z coordinate along the optical axis.
    dz = step in propagation along OA
    DDX step in xy plane, pixel size
    k0 = 2pi/lambda 
    foc = focal length
    Uz: starting field at z
    """
    Nprop = int ((zfin-zin)/dz)
    x = xx[0,:]

    z = zin
    for k in range  (Nprop):
        Gbeam_dz = ProgatorK(x,Uz,k0,-dz)
        Uz = Gbeam_dz
        z = z + dz
    return (z,Uz)
########################################################################
def ProgatorK(x,U0,k0,dz):
    """
    PROPAGATOR  in the Fourier space 
    x is the 1D vecotr of the x coordinate (y must be the same) they are used in the main code
    to compute the meshgrid

    U0 is the field at z_in
    dz is the displacement in z: NOTICE THAT DZ MUST BE NEGATIVE FOR FORWARD PROPOAGATION
    k0 = 2pi/wavelength
    putput: 
    Uz is the field propagated at z= z_in + dz
    """

    if U0.shape[0] != U0.shape[1]:
        print ('error in image size in ProgatorK')

    NN = U0.shape[0]
    NNx = x.shape[0]
    dx = x[1]-x[0]

    if (NN != NNx): 
        print ('error in x size in ProgatorK')
    #print ('NN=',NN,'; dx=',dx)

    Ufft = np.fft.fft2(U0)    ####2D FFT  of the oriignal field 
    Ffreq = 2*np.pi* np.fft.fftfreq(NN,dx)#### q is not the frequnecy!!!!!!
    ffx,ffy = np.meshgrid(Ffreq,Ffreq) 
    F2 = ffx*ffx + ffy*ffy
    phase = F2*dz/2/k0
    
    E = np.exp(-1j*phase) #à# propagator
    
    Uz = np.fft.ifft2(E*Ufft)
    return(Uz)
######################## #############################################
#################### plot initial FFT ################################
def Plot_initial(xx,yy):
    Gbeam = Gauss(xx,yy,1500)
    Fig0,ax0 = plt.subplots(1,2,figsize=(5,5))
    Fig0.suptitle(' -- intial conditions, all sizes in um  --',y=0.8)

    i0 = ax0[0].imshow(Gbeam)
    ax0[0].set_title('SLM intensity',fontsize=8)
    ax0[0].set_aspect('equal', adjustable='box')
    cbar = Fig0.colorbar(i0, ax=ax0[0], format='%.1e',fraction=0.046, pad=0.04)  # Format 

    xprime, Intens = PropFFT(xx,Gbeam,wav,foc)
    xxp,yyp = np.meshgrid(xprime,xprime)
    
    FOV_sample = xprime.max()- xprime.min()
    dx_prime = xprime[1]-xprime[0]

    #i1 = ax0[1].contour(xxp,yyp,Intens,levels = 20)
    i1 = ax0[1].imshow(Intens)
    #plt.colorbar(i1,ax = ax0[1],fraction=0.046, pad=0.04)
    ax0[1].set_title('sample intensity, no mode',fontsize=8)
    ax0[1].set_aspect('equal', adjustable='box')

    plt.tight_layout()
    return (FOV_sample, dx_prime)
#####################################################
#################### plot initial Fresnel ################################
def Plot_initial_Fresnel(xx,yy,InputBeam,scat):
    
    Fig0,ax0 = plt.subplots(1,3,figsize=(9,4))
    Fig0.suptitle(' -- intial conditions, all sizes in um  --',y=0.75)

    i0 = ax0[0].imshow(np.abs(InputBeam))
    ax0[0].set_title('SLM intensity',fontsize=8)
    ax0[0].set_aspect('equal', adjustable='box')
    cbar = Fig0.colorbar(i0, ax=ax0[0], format='%.1e',fraction=0.046, pad=0.04)  # Format 

    zout,UzOut = Fresnel_FREEpropagation(xx,yy,zin,zfin,dz,DDx,k0,foc,InputBeam)
    
    i1 = ax0[1].imshow(np.abs(UzOut))
    ax0[1].set_title('sample intensity, no mode',fontsize=8)
    ax0[1].set_aspect('equal', adjustable='box')

    zout,UzOut = Fresnel_FREEpropagation(xx,yy,zin,zfin,dz,DDx,k0,foc,InputBeam*scat)
    i2 = ax0[2].imshow(np.abs(UzOut))
    ax0[2].set_title('sample scattered intensity',fontsize=8)
    ax0[2].set_aspect('equal', adjustable='box')
    Intensita_scat = np.sum(np.abs(UzOut)**2)
    plt.tight_layout()
    plt.show()

    return Intensita_scat 
#####################################################
### SLM space
def Define_EP(DX,rebin=2, pixels=5 ):
    ### DX is the size of the entrance pupil in pixels 
    #### pixels is the pixel size of the SLM in um
    pixel_size = pixels
    Nx_SLM , Ny_SLM = (int(DX/rebin),int(DX/rebin))
    
    x = np.linspace(0,Nx_SLM-1, Nx_SLM)
    y = np.linspace(0,Ny_SLM-1, Ny_SLM)
    Dx_SLM = pixel_size * rebin # um
    Dy_SLM = pixel_size * rebin # um
    Magnification = 1.

    x = Magnification * Dx_SLM * x
    x = x - x.mean()
    y = Magnification * Dy_SLM * y
    y = y - y.mean()
    xx,yy = np.meshgrid(x,y)
    return (xx,yy)
###################################################################
def TPE_measurement(sample,E_SLM,scat):
    eta = 1000
    segnale = int( eta*1e3 * np.sum( np.abs(sample * (np.fft.fft2(scat * E_SLM/N/N  ))**4))  )
    return np.random.poisson(segnale)
###########################################
def TPE_measurement_Fresnel(xx,yy,zin,zfin,dz,DDx,k0,foc,sample,eta,E_SLM,scat):
    #eta = 1e6
    
    zout,UzOut = Fresnel_FREEpropagation(xx,yy,zin,zfin,dz,DDx,k0,foc,E_SLM*scat)
    itpe = np.abs(UzOut)**4
    segnale = int( eta*np.sum( np.abs(sample * itpe))  )

    """     
    Floc,Aloc = plt.subplots(1,2,figsize = (8,4))
    Aloc[0].imshow(E_SLM.real)
    Aloc[1].imshow(np.abs(UzOut)**2)
    Aloc[1].set_title(str(segnale)+' ; '+str(itpe.max())+' ;'+str(itpe.min()))
    plt.show()
    """
    
    return np.random.poisson(segnale)

###################################################################
def Mask_Circle(N,N0):
    N2 = int(N/2)
    maschera = np.zeros((N,N))

    for i in range(N):
        for j in range(N):
            if ((i-N2)**2 + (j-N2)**2) < N0**2:
                maschera[i,j] = 1
    #print ("mask:",N,N0)
    return (maschera)
###########################################
def Mask_Gauss(N,N0):
    N2 = int(N/2)
    maschera = np.zeros((N,N))

    for i in range(N):
        for j in range(N):
                maschera[i,j] = np.exp(-( (i-N2)**2 + (j-N2)**2)/N0**2)
    #print ("mask:",N,N0)
    return (maschera)
##################################################################################
def sample_choice(sampletype,N):
    N0 = int(N/8)

    if sampletype == 'layer':
        sample = np.ones((N,N)) #fluorescent plane
    elif sampletype == 'bead':
        sample = np.zeros((N,N)); sample[0,0] = 1;    #single beacon
    elif sampletype == 'sphere': 
        sample = Mask_Circle(N,N0)
    elif sampletype == 'Gauss': 
        sample = Mask_Gauss(N,N0)
    else:
        print ('layer, bead, sphere or Gauss')

    return(sample)
###############################################################################
def Gaussbeam(xx,yy,z,k0,w0,foc):
    zR = w0*w0*k0/2. 
    zf = z-foc
    rr = xx**2 +yy**2
    Gbeam = zR/(zR-1j*zf) * np.exp(-k0*rr/(2*(zR-1j*zf)))
    """
    print ('comp w0 =',2*foc/(k0*w0)/np.sqrt(1 + (foc/zR)**2),' um')
    print ('Rayleigh range=',zR, 'EP diameter=', w0*np.sqrt(1 + (foc/zR)**2))
    print (zf)
    """
    return Gbeam

###################################à   MAIN ###########################
rebin = 1
DX = 64    ## number of pixels of the SLM
pixels = 2.5   ## pixel size on  of the SLM  in um
xx,yy = Define_EP(DX,rebin,pixels)  ## all in here, there is also a rebinning of the SLM

N_modes =  16 # per side, total n of modes in the square of it and it is Nk_modes below
N = xx.shape[0]
FOV = xx.max() - xx.min()  ### this is the FOV on the Entrance pupil
DDx = xx[0,1]- xx[0,0]
print ('field on the Entrance pupil=',round(FOV,2),' um; with spatial resolution ',round(DDx,2),' [um]')
print ('the number of pixels on the EP is =',N)
print ('The number of modes is =',N_modes)

wav = 0.8  ### in um wavelength
w0 = 8 # um 
k0 = 2 * np.pi / wav
foc = 1000*180./20. ## in um 
k0 = 2*np.pi/wav 
zR = np.pi*w0**2/wav

width  = FOV/6.   ### widht of the Gaussian beam on the SLM
###### this is for the FResnel propagation
zin = foc*0.8
zfin = foc
#dz = 0.005*foc
DeltaZ = zfin - zin
dz = DeltaZ
wz = w0 * np.sqrt(1+((zin-foc)/zR)**2)   ###### this is for the FResnel propagation
print ('The radius of the beam at the EP is =',wz, '[um]')

E_gR = np.ones((N,N), dtype="complex")                    ######### input nbeam on the SLM
Gbeam = Gauss(xx,yy,3000)  #I use a narrow  Guassian baem to enalarge the spot on the sample plane, otherwie a single pixel will result 
Fascio = Gaussbeam(xx,yy,zin,k0,w0,foc)

#print ('field  of view on the sample=',round(FOV_sample,2),' um;  dx pn the sample:',round(dx_prime,2),' [um]')
############## here you choose the modes #######################à
#fattore_bordo          = 0.15  ### this is to reduce the scanning area of the spots : 1 is the full FOV
fattore_bordo = 0.95 *DDx * FOV /DeltaZ / wav
RiskFactor = wav * DeltaZ * fattore_bordo /(DDx *FOV) 
print ('Nprop = ', int((zfin-zin)/dz), 'Risk factor [<1]= ',RiskFactor)

flag_reshuffle         = 'n'
#Nk_modes,Modes, Mode_R = Create_Mmatrices_absolute(N,N_modes,xx,foc,wav, FOV,fattore_bordo,flag_reshuffle)
Nk_modes,Modes, Mode_R = Create_Mmatrices_absolute_Fresnel(N,N_modes,xx,foc,wav,(zfin-zin), FOV,fattore_bordo,flag_reshuffle)

print('modes#',Modes.shape)
####################################################à
#####   initializations, HOLOGRaphy loop
####################################################à
maxScat = 0.95  ### this is the maximum  amplitude of the scattering  ---->>>>>>>>>>>QUI CAMBIA MAXSCAT 
scat = np.exp(1j*2*np.pi*maxScat*np.random.rand(N,N)) #create a random phase scatterer

#FOV_sample, dx_prime = Plot_initial_Fresnel(xx,yy)    
Int_Scat_0 = Plot_initial_Fresnel(xx,yy,Fascio,scat)
print ('MaxScat= ', maxScat,' ; initial total intensity',Int_Scat_0)

theta = np.array([0, 2*np.pi/3, 4*np.pi/3]) #reference phase values
Amp_Modes = np.zeros((Nk_modes),dtype='complex')

C = np.zeros((N,N),dtype= 'complex')
f = 0.3 #####     energy fraction going into the testing M
I2ph = np.zeros((3))  #### this are the intensities measured with the 3 phases
    
##########################    initializations and plot modes 
flag = input('do you want to plot the modes? ')
if (flag == 'y'):
    print ('be patient....')
    weight_central = 0.5   ### weight of the central fixed spot
    #PlotModes(N_modes,Modes,xx,Gbeam,wav,foc,dx_prime, weight_central,Mode_R )
    PlotModes_Fresnel(N_modes,Modes,xx,yy,Fascio,zin,zfin,dz,DDx,k0,wav,foc,weight_central)
################################ sample ######################
sampletype ='layer'
sample = sample_choice( 'layer',N )   ##Gauss, bead 
print ('sampletype is ', sampletype,sample.max(),sample.min())
eta = 1e4 ### the efficiency 
####################à generate Phase for Sharp 
#################### this the Digital Holography loop
iter = 20 ###################à  this can be changed. The more the modes the less iteration
signals = np.zeros((Nk_modes,iter))
plt.figure()
for i in range (iter):
    for m in range(Nk_modes): #mode-stepping loop            
        for p in range(np.size(theta)): #phase-stepping loop
            fase = np.angle( np.sqrt(f) * np.exp(1j*Modes[:,:,m] + 1j*theta[p]) + np.sqrt(1-f) * np.exp(1j*np.angle(C)) )
            E_SLM = Fascio * np.exp(1j * fase ) 
            ### the angle of E_SLM is the phase to dump onto the SLM, but you need to de-bin it by the rebin factor 
            ## I2ph[p] = TPE_measurement(sample, E_SLM, scat) #get 2-photon signal THIS IS THE POINT WERE THE MEASUREMENTE WOTH PMT MUST BE INTRODUCED 
            I2ph[p] = TPE_measurement_Fresnel(xx,yy,zin,zfin,dz,DDx,k0,foc,sample,eta,E_SLM,scat)
        signals[m,i] = np.mean(I2ph) #mean signal over all phase steps
       # print (m,i,signals[m,i])
        Amp_Modes[m] = np.sum(np.sqrt(I2ph) * np.exp(+1j*theta)) / np.size(theta) #retrieving a = |a|*exp(1j*phi_m), we multiply with exp(+1j*theta) instead of exp(-1j*theta), because we want to directly calculate the correction phase )
        C   += Amp_Modes[m] * np.exp(1j*Modes[:,:,m]) #for DASH, immediately update the correction mask
    print ('iter=', iter-i,'; signal=', round(signals[:,i].mean(),1))
    
    ##################  final plot of the results #####################

plt.plot(np.ravel(signals,order='F'))
plt.xlabel(' number of modes ')
plt.ylabel(' signals on the FOV ')
#Gbeam = Gauss(xx,yy,1500)  #I use a narrow  Guassian baem to enalarge the spot on the sample plane, otherwie a single pixel will result 

FigOut,axOut = plt.subplots(2,2,figsize = (8,8))
FigOut.suptitle('MaxScat = ' + str(maxScat) + '; Modes:' + str(Nk_modes) + '; edge:' + str(fattore_bordo))
axOut[0,0].plot(np.log(np.abs(Amp_Modes)))
axOut[0,0].set_xlabel(' # of modes')
axOut[0,0].set_ylabel(' log(|Amp of mode|)')
iC = axOut[0,1].imshow(np.angle(C))
axOut[0,1].set_title('angle(Corr)')
cbar = plt.colorbar(iC, ax=axOut[0,1],fraction=0.046, pad=0.04) 
cbar.set_label('radiants', rotation=270)

zoutL, Uprop = Fresnel_FREEpropagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Fascio*np.exp(1j*np.angle(C)) * scat )
i10 = axOut[1,0].imshow(np.abs(Uprop)**2,cmap='hot')
IntCorr = np.abs(Uprop)**2
##################### reshift the solution so to have the orrection at the center ##### 
###à################# this is necessary since the correction matrix correct for the largest value on th FOV which is not always on the center.

#mmax = CenterCorrectedMatrix(xx,yy,Nk_modes,IntCorr,Modes,C,wav,foc)  ## routine to identify the shift from the center of the solution

## mmax is the mode to reshift the solution at the center , now show the result  
#### redocmpute the corrected spot adding the shifting of the mmax mode
#xprime, IntCorr =  PropFFT(xx,Gbeam * np.exp(1j*np.angle(C)) * scat * np.exp(-1j*Modes[:,:,mmax]),wav,foc)
axOut[1,0].set_title('Corrected beam')
plt.colorbar(i10,ax = axOut[1,0])

zoutL, Uprop = Fresnel_FREEpropagation(xx,yy,zin,zfin,dz,DDx,k0,foc,Fascio* scat )
i11 =axOut[1,1].contourf(xx,yy,np.abs(Uprop)**2)
IntCrude = np.abs(Uprop)**2

axOut[1,1].set_title('Orig. scatt beam,')
plt.colorbar(i11,ax = axOut[1,1])
S0,N0,S1,N1 = EvaluateSN(IntCorr, IntCrude)
print ('intensities, Sum0=',round(S0,1),';Noise =',round(N0,1),'; S/N = ',round(S0/N0,1))
print ('intensities, Sumcorr=',round(S1,1),';Noise =',round(N1,1), '; S/N = ',round(S1/N1,1))

print ('ratio TPE intensities =', round((IntCorr.max()/IntCrude.max())**2,1))
