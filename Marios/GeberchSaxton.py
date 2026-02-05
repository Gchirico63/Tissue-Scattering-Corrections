""" 
Gerberch-Saxton exploratio

Giberto 17 MAy 2024

"""
import numpy as np
import matplotlib.pyplot as plt
import scipy 
import os 
import pandas as pd 

##################### SUB
"""
This is the old Molly May routines for the creation of the sample and sampletype and a few other subroutines. 
It must be run anyway   
"""
##################################################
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
##################################################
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
    #### NOTICE. AS IT IS dz must be negative to propagate forward!!!!! 
    if U0.shape[0] != U0.shape[1]:
        print ('error on U, it is not square')
    ######### must be squared 
    NN = U0.shape[0]
    NNx = x.shape[0]
    dx = x[1]-x[0]

    if (NN != NNx): 
        print ('error on the size, x.size is not U.size[0]')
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

########################  rebin  a matrix
def Mat_reduce(A,m):
    N,N= A.shape
    m = int(m/2)*2
    Ar = np.zeros((N,N))
    for i in np.arange(0,N,m):
        for j in np.arange(0,N,m):
            for k in range(m):
                for h in range(m):
                    Ar[i+k,j+h] = A[i,j]
    return Ar

############# standard GS algorithm with FFT
def GS_Python(img, maxIter):

    
    height, width = img.shape
    
    # --- Assumptions
    measuredAmplitudeSpace    = np.sqrt(img)
    measuredAmplitudeFourier  = np.ones((height, width))
    
    # --- Starting point
    currentPhaseSpace         = np.random.rand(height, width)
    #currentPhaseSpace = Mat_reduce(currentPhaseSpace,2)
    # --- Initialization
    currentPhaseFourier       = np.ones((height, width))

    currentSpace = measuredAmplitudeSpace * np.exp(currentPhaseSpace * 1j)

    for iter in range(maxIter):
        # --- Enforce measured amplitude constraint in the Fourier domain
        currentFourier            = np.fft.fft2(currentSpace)
        currentPhaseFourier       = np.angle(currentFourier)
        #currentPhaseFourier       = Mat_reduce(currentPhaseFourier ,2)
        currentFourier            = measuredAmplitudeFourier * np.exp(1j * currentPhaseFourier)

        # --- Enforce measured amplitude constraint in the spatial domain
        currentSpace              = np.fft.ifft2(currentFourier)
        currentPhaseSpace         = np.angle(currentSpace)
        #currentPhaseSpace       = Mat_reduce(currentPhaseSpace ,2)
        currentSpace              = measuredAmplitudeSpace * np.exp(1j * currentPhaseSpace)

    return currentPhaseFourier
#####################   revised GS with Fresnel propagation

########################### direct   GS FResnel
def GS_Python_FR(img, x, k0,dz, maxIter):
### this uses Fresnel instead of FFT
####   one step algorithm
    height, width = img.shape
    
    # --- Assumptions
    measuredAmplitudeSpace    = np.sqrt(img)
    measuredAmplitudeFourier  = np.ones((height, width))
    
    # --- Starting point
    currentPhaseSpace         = np.random.rand(height, width)
    #currentPhaseSpace = Mat_reduce(currentPhaseSpace,2)
    # --- Initialization
    currentPhaseFourier       = np.ones((height, width))

    currentSpace = measuredAmplitudeSpace * np.exp(currentPhaseSpace * 1j)

    for iter in range(maxIter):
        # --- Enforce measured amplitude constraint in the Fourier domain
        currentFourier            = ProgatorK(x,currentSpace,k0,-dz)
        
        currentPhaseFourier       = np.angle(currentFourier)
        currentFourier            = measuredAmplitudeFourier * np.exp(1j * currentPhaseFourier)

        # --- Enforce measured amplitude constraint in the spatial domain
        currentSpace              = ProgatorK(x,currentFourier,k0,+dz)
        currentPhaseSpace         = np.angle(currentSpace)
        #currentPhaseSpace       = Mat_reduce(currentPhaseSpace ,2)
        currentSpace              = measuredAmplitudeSpace * np.exp(1j * currentPhaseSpace)

    return currentPhaseFourier

####################### inverted  GS FResnel
def GS_Python_iFR(img, x, k0,dz, RPhase,maxIter):
### this uses Fresnel instead of FFT
####   one step algorithm
    height, width = img.shape
    
    # --- Assumptions
    measuredAmplitudeSpace    = np.sqrt(img)
    measuredAmplitudeFourier  = np.ones((height, width))
    
    # --- Starting point
    currentPhaseSpace         = np.random.rand(height, width)
    # --- Initialization
    #currentPhaseFourier       = np.ones((height, width))
    currentPhaseFourier       = RPhase   
    currentSpace              = measuredAmplitudeSpace * np.exp(currentPhaseSpace * 1j)

    for iter in range(maxIter):
        # --- Enforce measured amplitude constraint in the Fourier domain
        currentFourier              = measuredAmplitudeFourier * np.exp(1j * currentPhaseFourier)

        currentSpace                = ProgatorK(x,currentFourier,k0,+dz)
        currentPhaseSpace           = np.angle(currentSpace)
        # --- Enforce measured amplitude constraint in the spatial domain
        currentSpace                = measuredAmplitudeSpace * np.exp(1j * currentPhaseSpace)

        currentFourier              = ProgatorK(x,currentSpace,k0,-dz)
        currentPhaseFourier         = np.angle(currentFourier)
        # --- Enforce measured amplitude constraint in the Fourier domain
        currentFourier              = measuredAmplitudeFourier * np.exp(1j * currentPhaseFourier)

        
    return currentPhaseFourier
####################### inverted  2 steps GS FResnel
def GS_Python_iFR_2step(img, x, k0,dz, maxIter):
### this uses Fresnel instead of FFT
####   one step algorithm
    height, width = img.shape
    dz1 = dz2 = 0.5 * dz
    # --- Assumptions
    measuredAmplitudeSpace    = np.sqrt(img)
    measuredAmplitudeFourier  = np.ones((height, width))
    
    # --- Starting point
    currentPhaseSpace         = np.random.rand(height, width)
    #currentPhaseSpace = Mat_reduce(currentPhaseSpace,2)
    # --- Initialization
    currentPhaseFourier_1       = np.ones((height, width))
    currentPhaseFourier_2       = np.ones((height, width))
    currentSpace              = measuredAmplitudeSpace * np.exp(currentPhaseSpace * 1j)

    for iter in range(maxIter):
        # --- Enforce measured amplitude constraint in the Fourier domain
        currentFourier_1              = measuredAmplitudeFourier * np.exp(1j * currentPhaseFourier_1)
        currentFourier_2              = ProgatorK(x,currentFourier_1,k0,+dz1)
        intermediateFourier           = np.exp(1j * currentPhaseFourier_2)   

        currentSpace                = ProgatorK(x,currentFourier_2*intermediateFourier,k0,+dz2)
        currentPhaseSpace           = np.angle(currentSpace)
        # --- Enforce measured amplitude constraint in the spatial domain
        currentSpace                = measuredAmplitudeSpace * np.exp(1j * currentPhaseSpace)
    ### backpropagate
        A                           = ProgatorK(x,currentSpace,k0,-dz2)
        currentFourier              = A/currentFourier_2
        currentPhaseFourier_2       = np.angle(currentFourier)
        B                           = ProgatorK(x,A*np.exp(-1j*currentPhaseFourier_2),k0,-dz1)
        # --- Enforce measured amplitude constraint in the Fourier domain
        currentPhaseFourier_1       = np.angle(B)
        currentFourier              = measuredAmplitudeFourier * np.exp(1j * currentPhaseFourier_1)

        
    return currentPhaseFourier_1,currentPhaseFourier_2

####################### inverted  3 steps GS FResnel
def GS_Python_iFR_3step(img, x, k0,dz, RPhase,maxIter):
### this uses Fresnel instead of FFT
####   one step algorithm
    height, width = img.shape
    dz1 = dz2 = 0.3 * dz
    dz3 = 0.4 * dz
    # --- Assumptions
    measuredAmplitudeSpace    = np.sqrt(img)
    measuredAmplitudeFourier  = np.ones((height, width))
    
    # --- Starting point
    currentPhaseSpace         = np.random.rand(height, width)
    #currentPhaseSpace = Mat_reduce(currentPhaseSpace,2)
    # --- Initialization
    currentPhaseFourier_1       =  RPhase/3 # np.zeros((height, width))
    currentPhaseFourier_2       =  RPhase/3 #np.zeros((height, width))
    currentPhaseFourier_3       =  RPhase/3 #np.zeros((height, width))
    currentSpace                = measuredAmplitudeSpace * np.exp(currentPhaseSpace * 1j)
    currentFourier              = measuredAmplitudeFourier * np.exp(1j * currentPhaseFourier_1)

    for iter in range(maxIter):
        # --- Enforce measured amplitude constraint in the Fourier domain
        ####  forward 
        ##### enforce partialla the pahse on the slm
        #currentPhaseFourier_1 =  RPhase/3 
        
        peso0 = iter/(maxIter-1)
        peso1 = (maxIter-1-iter)/(maxIter-1)
        currentPhaseFourier_1 =  np.angle(currentFourier) # * (peso0) + (peso1)*RPhase/3
        #currentPhaseFourier_1 =  np.angle(currentFourier) * (1-np.exp(-peso0*50/maxIter)) + np.exp(-peso0*50/maxIter) * RPhase/3
        

        currentFourier_1              = measuredAmplitudeFourier * np.exp(1j * currentPhaseFourier_1)
        currentFourier_2              = ProgatorK(x,currentFourier_1,k0,+dz1)
        intermediateFourier           = np.exp(1j * currentPhaseFourier_2)   

        currentFourier_3              = ProgatorK(x,currentFourier_2*intermediateFourier,k0,+dz2)
        intermediateFourier           = np.exp(1j * currentPhaseFourier_3)   
        currentSpace                  = ProgatorK(x,currentFourier_3*intermediateFourier,k0,+dz3)
        currentPhaseSpace             = np.angle(currentSpace)
        # --- Enforce measured amplitude constraint in the spatial domain
        currentSpace                = measuredAmplitudeSpace * np.exp(1j * currentPhaseSpace)

    ### backpropagate
        A                           = ProgatorK(x,currentSpace,k0,-dz3)
        currentFourier              = A/currentFourier_3
        currentPhaseFourier_3       = np.angle(currentFourier)
        B                           = ProgatorK(x,A*np.exp(-1j*currentPhaseFourier_3),k0,-dz2)
        currentFourier              = B/currentFourier_2
        currentPhaseFourier_2       = np.angle(currentFourier)
        C                           = ProgatorK(x,B*np.exp(-1j*currentPhaseFourier_2),k0,-dz1)
        currentFourier              = C/currentFourier_1        

# --- Enforce measured amplitude constraint in the Fourier domain
        currentPhaseFourier_1       = np.angle(C)
        currentFourier              = measuredAmplitudeFourier * np.exp(1j * currentPhaseFourier_1)

        
    return currentPhaseFourier_1,currentPhaseFourier_2,currentPhaseFourier_3


"""  
########## ################### MAIN ##########################
"""  
os.chdir("C:\\Users\\Giber\\Downloads")
path = os.getcwd()

dz = 10 ### in micrometers
k0 = 2*np.pi/0.8 ### in 1/um
N= 64
x=np.linspace(-10,10,N)   #### in um 
xx,yy = np.meshgrid(x,x)
height, width = xx.shape

############  randomphase for scattering
scatAmp = 0.3
RandPhase = np.pi - 2*np.pi*np.random.rand(height, width)
RandPhase_4 = scatAmp*Mat_reduce(RandPhase,4)

Average_deltaPhase = np.zeros((height,width))

k0 = 2*np.pi/0.8 
w0 = 3 
foc = 8000
Dz = 30
z= foc-Dz

alfaM = 0.7
maxIter = 60
contatore = 0
Gbeam0 = Gaussbeam(xx,yy,z,k0,w0,foc)
OrderFR = int(input('Fresnel order [1,2,3] ? '))

for alfax in np.arange(-alfaM,alfaM,12):
    alfay = np.sqrt(alfaM**2 - alfax**2)
    if (alfax <0):
        alfay = -alfay
    print (alfax,alfay)
    
    GbeamT = Gbeam0*np.exp(1j*xx*alfax+1j*yy*alfay) + Gbeam0*np.exp(-1j*xx*alfax-1j*yy*alfay)

    E_sample = ProgatorK(x,GbeamT*np.exp(1j*RandPhase_4),k0,-Dz)

    Ref_Phase_Fourier = np.angle(GbeamT)   ####this is without the scattering

    img = np.abs(E_sample)

    Phase = GS_Python(img, maxIter)   ### standard FT GS
    if (OrderFR == 1): 
#    Phase_FR = GS_Python_FR(img, x, k0,dz, maxIter)   ##   First order Frensle GS
    #### dirst order Fresnel 
        Phase_FR = GS_Python_iFR(img, x, k0,dz, Ref_Phase_Fourier,maxIter)   ##   Frensle GS
    elif (OrderFR == 2):
        Phase_FR1,Phase_FR2 = GS_Python_iFR_2step(img, x, k0,dz, maxIter)   ##   Frensle GS
        Phase_FR = Phase_FR1 + Phase_FR2 
    elif (OrderFR ==3):
    ## third order Fresnel correction 
        Phase_FR1,Phase_FR2,Phase_FR3 = GS_Python_iFR_3step(img, x, k0,dz, Ref_Phase_Fourier,maxIter)   ##   Frensle GS
        Phase_FR = Phase_FR1 + Phase_FR2 + Phase_FR3
    else: 
        print ('error in OrderFR')
        break

    Average_deltaPhase = Average_deltaPhase + (Phase_FR - Ref_Phase_Fourier)
    contatore = contatore + 1

Average_deltaPhase = Average_deltaPhase/float(contatore)

df = pd.DataFrame(data=Average_deltaPhase)
df.to_csv('data.csv')
print ('I am saving the difference of phase in data.csv')

############à NOW SHOWING

fig,axM = plt.subplots(3,3,figsize=(8,8))

axM[0,0].imshow(np.abs(img))
axM[0,0].set_title('target image')
axM[0,0].axis('off')

axM[0,1].imshow(Phase)
axM[0,1].set_title('Phase_GS')
axM[0,1].axis('off')

### normal GS
currentFourier            = np.exp(1j * Phase)
currentSpace              = np.fft.ifft2(currentFourier)

###### nonw test
if (OrderFR == 1) :
### first order Fresnel 
    currentFresnel            = np.exp(1j * Phase_FR)
    currentSpace_FR           = ProgatorK(x,currentFresnel,k0,+dz)   ### first order Fresnel
 ### or FResnel 
elif (OrderFR == 2):
### for the third order Fresnle 
    currentFresnel1            = np.exp(1j * Phase_FR1)
    currentFresnel2            = np.exp(1j * Phase_FR2)
    currentSpace_FR            = ProgatorK(x,  ProgatorK(x,currentFresnel1,k0,+dz*0.5) * currentFresnel2 , k0,+dz*0.5)
elif (OrderFR == 3):
### for the third order Fresnle 
    currentFresnel1            = np.exp(1j * Phase_FR1)
    currentFresnel2            = np.exp(1j * Phase_FR2)
    currentFresnel3            = np.exp(1j * Phase_FR3)
    currentSpace_FR = ProgatorK(x,  ProgatorK(x,  ProgatorK(x,currentFresnel1,k0,+dz*0.3) * currentFresnel2 , k0,+dz*0.3)*currentFresnel3,k0,+dz*0.4) 

"""
figPhase, axPhase = plt.subplots(1,3,figsize=(9,4))
i0 = axPhase[0].imshow(Phase_FR1)
axPhase[0].axis('off')
plt.colorbar(i0)
i1 = axPhase[1].imshow(Phase_FR2)
axPhase[1].axis('off')
plt.colorbar(i1)
i2 = axPhase[2].imshow(Phase_FR2)
axPhase[2].axis('off')
plt.colorbar(i2)
"""

axM[0,2].imshow(np.abs(currentSpace))
axM[0,2].set_title('REcov. Img')
axM[0,2].axis('off')

#axM[1,1].contourf(xx,yy,Mat_reduce(Phase_FR,2))
axM[1,1].imshow(Phase_FR)
axM[1,1].set_title('Fresn. Phase')
axM[1,1].axis('off')


axM[1,0].imshow(np.angle(GbeamT*np.exp(1j*RandPhase_4)))
axM[1,0].set_title('Init phase SLM')
axM[1,0].axis('off')
axM[1,2].imshow(np.abs(currentSpace_FR))
axM[1,2].set_title('Recov. GS-FR')
axM[1,2].axis('off')


i20 = axM[2,0].imshow(Phase_FR - Ref_Phase_Fourier)
axM[2,0].set_title('Phase_FR - Ref_Phase_Fourier',fontsize = 8)
plt.colorbar(i20,ax = axM[2,0])
axM[2,0].axis('off')

D0 = np.abs(currentSpace).max()
base0 = np.mean(np.abs(currentSpace)[int(N/2),0:5])
base0 = (base0 + np.mean(np.abs(currentSpace)[int(N/2),N-5:N]))*0.5

#axM[2,0].plot( (np.abs(currentSpace)[int(N/2),:] - base0) / D0)
#axM[2,0].plot( (np.abs(currentSpace)[:,int(N/2)] - base0) / D0)

D1 = np.abs(img).max()
base1 = np.mean(np.abs(img)[int(N/2),0:5])
base1 = (base0 + np.mean(np.abs(img)[int(N/2),N-5:N]))*0.5


#axM[2,0].plot((np.abs(img)[int(N/2),:] - base1) / D1)
#axM[2,0].plot((np.abs(img)[:,int(N/2)] - base1) / D1)

D2 = np.abs(currentSpace_FR).max()
base2 = np.mean(np.abs(currentSpace_FR)[int(N/2),0:5])
base2 = (base2 + np.mean(np.abs(currentSpace_FR)[int(N/2),N-5:N]))*0.5

#axM[2,0].plot( (np.abs(currentSpace_FR)[int(N/2),:] - base2) / D2)
#axM[2,0].plot( (np.abs(currentSpace_FR)[:,int(N/2)] - base2) / D2)


Amat = [[1,1,1],[1,4,1],[1,1,1]]

#prova2 = scipy.signal.convolve2d(np.abs(currentSpace_FR),Amat,'same')
i22 = axM[2,2].imshow(RandPhase_4)
axM[2,2].set_title('Scatt Phase',fontsize = 8)
plt.colorbar(i22,ax = axM[2,2])
axM[2,2].axis('off')

#phase2 = scipy.signal.convolve2d(Phase,Amat,'same')
i21 = axM[2,1].imshow(Average_deltaPhase)
axM[2,1].set_title('Delta ph aver',fontsize = 8)
axM[2,1].axis('off')
plt.colorbar(i21,ax = axM[2,1])



fname = 'figureGS.png'
fig.savefig(fname)
print ('figure saved in ',fname, '; path:', path)
plt.show()
############### output 
 
