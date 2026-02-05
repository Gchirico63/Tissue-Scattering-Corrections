import numpy as np 
import matplotlib.pyplot as plt
import random


def discreto(x,y,d,ms):
    N_d = y.size
    sx_d = x[1]-x[0]
    ratio = int(d/sx_d)

    if ratio != d/sx_d:
        print ("no way, the steps must be proportional")
    N_d_c = int( N_d / ratio)
    
    DIS_d = np.zeros(N_d_c)
    x_d   = np.zeros(N_d_c)
    
    for k in range (N_d_c):
        DIS_d[k] = y[ratio*(k-1)+ms]
        x_d[k] = x[ratio*(k-1)+ms]
        #print (k,ratio*(k-1),y[ratio*(k-1)])
        for i in np.arange(1,ratio):
         #   print (i)
            DIS_d[k] = DIS_d[k] + y[ratio*(k-1)+i+ms] 

    return x_d,DIS_d

def Dente(x,delta):
    N= x.size
    N2 = int(N/2)
    Dx = x[1]-x[0]
    idelta = int(delta/Dx)

    if (N2 != N/2):
        print ('USE EVEN SIZE!! ')

    T = np.zeros((N))
    for i in np.arange(N2-idelta, N2+idelta):
        T[i]= 1
    
    return (T)

def Gaussiana(x,mu,var):
    return (np.exp(-(x-mu)**2/var))

Xmax = 2
Xmin = -2
Dx = 0.05  #### high resolution
N =int((Xmax - Xmin)/Dx)
print ('N=',N)
x = np.linspace(-2,2,N)
Dx = x[1]-x[0]

MM = 6 #### EVEN 
delta = MM*Dx ## um


funzione = Gaussiana(x,0,0.5)
R = np.random.rand(x.size)
funzione = funzione+funzione*0.5*(2*R-1)

x_d,fun_d0 = discreto(x,funzione,delta,0)
x_d,fun_d1 = discreto(x,funzione,delta,1)
if (MM == 4):
    x_d,fun_d2 = discreto(x,funzione,delta,2)
    x_d,fun_d3 = discreto(x,funzione,delta,3)
elif (MM==6):
    x_d,fun_d2 = discreto(x,funzione,delta,2)
    x_d,fun_d3 = discreto(x,funzione,delta,3)
    x_d,fun_d4 = discreto(x,funzione,delta,4)
    x_d,fun_d5 = discreto(x,funzione,delta,5)

ratio = int(x.size/x_d.size)

fig,ax = plt.subplots(2,2,figsize=(3,3))
ax[0,0].bar(x_d-delta,fun_d0/ratio,color ='blue',  alpha=0.3,
		width = 0.1)
ax[0,0].bar(x_d-delta,fun_d1/ratio,color ='green',  alpha=0.3,
		width = 0.1)
ax[0,0].plot(x,funzione)
ax[0,0].set_title('binned '+str(MM))

ax[0,1].bar(x_d-delta,fun_d1-fun_d0,color ='green',  alpha=0.3,
		width = 0.1,label = 'H1-H0')
if (MM==4):
    ax[0,1].bar(x_d-delta,fun_d2-fun_d3,color ='green',  alpha=0.3,
		width = 0.1,label = 'H2-H3')
if (MM==6):
    ax[0,1].bar(x_d-delta,fun_d2-fun_d3,color ='blue',  alpha=0.3,
		width = 0.15,label = 'H2-H3')
    ax[0,1].bar(x_d-delta,fun_d4-fun_d5,color ='red',  alpha=0.3,
		width = 0.18,label = 'H4-H5')


ax[0,1].set_title('Histogram difference')
ax[0,1].legend(loc='upper right')


"""
RecoverF[2] = fun_d1[0]-RecoverF[1]
RecoverF[3] = fun_d0[1]-RecoverF[2]
RecoverF[4] = fun_d1[1]-RecoverF[3]
RecoverF[5] = fun_d0[2]-RecoverF[4]
"""

RecoverF = np.zeros((N))
print ('MM=',MM)
if (MM == 2):
    RecoverF[1] = fun_d0[0]/float(MM-1)
    for k in np.arange(1,int(N/MM)):
        RecoverF[2*k] = fun_d1[k-1] - RecoverF[2*k-1]
        RecoverF[2*k+1] = fun_d0[k] - RecoverF[2*k]
elif (MM == 4):
    RecoverF[0] = fun_d0[0]/float(MM-1) 
    RecoverF[1] = fun_d0[0]/float(MM-1) 
    RecoverF[2] = fun_d0[0]/float(MM-1) 
    for k in np.arange(1,int(N/MM)):
        RecoverF[4*k-1] = fun_d0[k-1] - RecoverF[4*k-4] -RecoverF[4*k-3]-RecoverF[4*k-2]
        RecoverF[4*k] = fun_d1[k-1] - RecoverF[4*k-3] - RecoverF[4*k-2]- RecoverF[4*k-1]
        RecoverF[4*k+1] = fun_d2[k-1] - RecoverF[4*k-2] - RecoverF[4*k-1]- RecoverF[4*k]
        RecoverF[4*k+2] = fun_d3[k-1] - RecoverF[4*k-1] - RecoverF[4*k] - RecoverF[4*k+1]
elif (MM == 6):
    RecoverF[0] = fun_d0[0]/float(MM-1) 
    RecoverF[1] = fun_d0[0]/float(MM-1) 
    RecoverF[2] = fun_d0[0]/float(MM-1) 
    RecoverF[3] = fun_d0[0]/float(MM-1) 
    RecoverF[4] = fun_d0[0]/float(MM-1)
    for k in np.arange(1,int(N/MM)):
        RecoverF[MM*k-1] = fun_d0[k-1] - RecoverF[MM*k-MM] -RecoverF[MM*k-(MM-1)]-RecoverF[MM*k-(MM-2)]-RecoverF[MM*k-(MM-3)]-RecoverF[MM*k-(MM-4)]
        RecoverF[MM*k]   = fun_d1[k-1] - RecoverF[MM*k-(MM-1)]-RecoverF[MM*k-(MM-2)]-RecoverF[MM*k-(MM-3)]-RecoverF[MM*k-(MM-4)]-RecoverF[MM*k-(MM-5)]
        RecoverF[MM*k+1] = fun_d2[k-1] - RecoverF[MM*k-(MM-2)]-RecoverF[MM*k-(MM-3)]-RecoverF[MM*k-(MM-4)]-RecoverF[MM*k-(MM-5)] -RecoverF[MM*k-(MM-6)]
        RecoverF[MM*k+2] = fun_d3[k-1] - RecoverF[MM*k-(MM-3)]-RecoverF[MM*k-(MM-4)]-RecoverF[MM*k-(MM-5)] -RecoverF[MM*k-(MM-6)] - RecoverF[MM*k-(MM-7)]
        RecoverF[MM*k+3] = fun_d4[k-1] - RecoverF[MM*k-(MM-4)]-RecoverF[MM*k-(MM-5)]-RecoverF[MM*k-(MM-6)] -RecoverF[MM*k-(MM-7)] - RecoverF[MM*k-(MM-8)]
        RecoverF[MM*k+4] = fun_d5[k-1] - RecoverF[MM*k-(MM-5)]-RecoverF[MM*k-(MM-6)] -RecoverF[MM*k-(MM-7)] - RecoverF[MM*k-(MM-8)]- RecoverF[MM*k-(MM-9)]

ax[1,1].plot(x-delta,RecoverF)
ax[1,0].plot(x,funzione,label='original')
ax[1,0].plot(x-delta,RecoverF,'o',label='rebuilt')
ax[1,0].legend(loc='upper right')
plt.show()
