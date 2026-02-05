#importing required packages
from numpy import * 
import numpy as np
import matplotlib.pyplot as plt
import random
from mpl_toolkits.mplot3d import Axes3D
from IPython.display import display, clear_output
import pandas as pd
import os
import numpy as np
#from mayavi import mlab
from scipy.signal import correlate2d

##########################################################################
def compute_2d_correlation_map(matrix1, matrix2):
    """
    Compute the 2D correlation map between two NxN matrices.

    Parameters:
    - matrix1: 2D numpy array of shape (N, N)
    - matrix2: 2D numpy array of shape (N, N)

    Returns:
    - correlation_map: 2D numpy array representing the correlation map
    """
    # Ensure the matrices are 2D numpy arrays and of the same shape
    assert matrix1.shape == matrix2.shape, "Matrices must have the same shape"
    assert matrix1.ndim == 2 and matrix2.ndim == 2, "Matrices must be 2D"

    # Compute the 2D correlation map
    correlation_map = correlate2d(matrix1, matrix2, mode='full')
    
    return correlation_map

#########################################################################à
def RELOAD_Vscat3D(Nprop,Ns,fnome):
    df = pd.read_csv(fnome, sep='\t')

# Convert the DataFrame back to a numpy array
    V_reshaped = df.values

# Reshape to the original 3D matrix
    V = V_reshaped.reshape(Nprop, Ns, 2)

    print('Matrix V has been read from ', fnome)
    return (V)
#### now re-read it
############################################################
def RELOAD_Gscat(fnome):
    """
    reload the Gscat form the file fnome
    rturen G[n,N,Nprop]
    """
    df = pd.read_csv(fnome, sep='\t')

# Get the number of columns
    num_columns = len(df.columns) // 2

# Separate the real and imaginary parts
    real_parts = df.iloc[:, :num_columns].values
    imag_parts = df.iloc[:, num_columns:].values

# Reconstruct the complex matrix
    G_reload = real_parts + 1j * imag_parts

# Define the dimensions
    Nnew    = int(np.sqrt(G_reload.shape[0]))
    Mnew    = G_reload.shape[1]
# Reshape to the original 3D matrix
    Greload = G_reload.reshape(Nnew, Nnew, Mnew)
    print('G matrix has been read from '+ fnome)
    return (Greload)
#########################################################################à

def Plot_Gscats(NpL,G,stringa1,stringa2):
    FigG,axG = subplots(NpL,NpL,figsize = (6,6))
    FigG.suptitle(stringa1,y=0.95)
    mn = 0
    for m in range (NpropL):
        for n in range (NpropL):
            if (mn < G.shape[2]):
                axG[m,n].imshow(np.abs(G[:,:,mn])) 
                axG[m,n].axis('off')
                axG[m,n].set_title(str(mn),size=8,y=0.9) 
            else: 
                axG[m,n].axis('off')      
            mn = mn +1

    FigGp,axGp = subplots(NpL,NpL,figsize = (6,6))
    FigGp.suptitle(stringa2,y=0.95)
    mn = 0
    for m in range (NpL):
        for n in range (NpL):
            if (mn < G.shape[2]):
                axGp[m,n].imshow(np.angle(G[:,:,mn]),cmap='cool') 
                axGp[m,n].axis('off')
                axGp[m,n].set_title(str(mn),size=8,y=0.9)  
            else: 
                axGp[m,n].axis('off')       
            mn = mn +1
    return (0)
########################### plots 

path    =   r'Y:\Work\WP2_microptics\AdaptiveOptics\TestMolly_results\IBEAM'
os.chdir(path)
print(os.getcwd())

flag_choose = input('Import Gscat [G/g], Import Vscat [V/v], Import C angle [C/c]  ')
if (flag_choose == 'G') or (flag_choose == 'g'):
    fnomeG  = input(' Name of the Gscat file,  ')
    Gscat   = RELOAD_Gscat(fnomeG)
    Nprop   = Gscat.shape[2]
    NpropL  = int(np.sqrt(Nprop)) +1 
    print (Nprop, NpropL)
    stringa1 = 'Amplitude of Gscats'
    stringa2 = 'Phase of Gscats'
    Plot_Gscats(NpropL,Gscat,stringa1,stringa2)

    volume = np.random.rand(N, M, P)

    # Visualize the volume
    mlab.pipeline.volume(mlab.pipeline.scalar_field(volume))
    mlab.show()

elif (flag_choose == 'V') or (flag_choose == 'v'):
    fnomeV  = input(' Name of the Vscat3D file,  ')
    Nprop   = int(input('Nprop'))
    Ns      = int(input('Ns'))
    Vscat3D = RELOAD_Vscat3D(Nprop,Ns,fnomeV)

elif (flag_choose == 'C') or (flag_choose == 'c'):

    #fnomeC1 = input(' C1_matrix file,  ')
    fnomeC1 = 'C_Ns15_dRI0.1_Rnda.dat'
    df = pd.read_csv(fnomeC1, index_col=0)
# Convert the DataFrame back to a NumPy array if needed
    Cangle1 = df.to_numpy()
    #fnomeC2 = input(' C2_matrix file,  ')
    fnomeC2 = 'C_Ns15_dRI0.1_Rndd.dat'
    df = pd.read_csv(fnomeC2, index_col=0)
# Convert the DataFrame back to a NumPy array if needed
    Cangle2 = df.to_numpy()

    print (Cangle1.shape)

Nc = Cangle1.shape[0]
Nc2 = int(Nc/2)
F,A = plt.subplots(2,2,figsize=(6,6))
im0 = A[0,0].imshow(Cangle1)
A[0,0].axis('off')
A[0,0].set_title(fnomeC1)
plt.colorbar(im0,ax = A[0,0],fraction=0.046, pad=0.04)

im1 = A[0,1].imshow(Cangle2)
A[0,1].set_title(fnomeC2)
A[0,1].axis('off')
plt.colorbar(im1,ax = A[0,1],fraction=0.046, pad=0.04)

Diff = Cangle2-Cangle1
#im10 = A[1,0].imshow(Cangle1)
im10 = A[1,0].imshow(Diff,alpha=0.5,cmap='hot')
A[1,0].axis('off')
A[1,0].set_title("Diff Phase")
plt.colorbar(im10,ax = A[1,0],fraction=0.046, pad=0.04)

correlation_mapN1 = compute_2d_correlation_map(Cangle1, Cangle1)
correlation_mapN2 = compute_2d_correlation_map(Cangle2, Cangle2)
correlation_map = compute_2d_correlation_map(Diff, Diff)
im11 = A[1,1].imshow(correlation_map[Nc-Nc2:Nc+Nc2,Nc-Nc2:Nc+Nc2])
A[1,1].axis('off')
plt.colorbar(im11,ax = A[1,1],fraction=0.046, pad=0.04)
#A[1,1].imshow(correlation_mapN1,alpha=0.5, cmap= 'hot')


hist, bin_edges = np.histogram(Diff, density=True)
plt.figure(figsize=(3,3))
plt.bar(bin_edges[:-1],hist)
plt.xlabel('rad',fontsize=20)
plt.ylabel('Counts')

plt.show()

print ('diff on phase matrix:',Diff.mean(),' +/- ',Diff.std())

