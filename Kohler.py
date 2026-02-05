import numpy as np
import matplotlib.pyplot as plt
import os 


f1 = 50 ## mm
f2 = 100  ## mm

S1 = 50 ## mm
S2 = 150 

print ('f1 = ',f1,'  ; f2 = ', f2)

#p1 = float(input('p1 = ?'))

L = []
for p1 in np.arange(1.5*f1,6*f1,0.1*f1):

    q1 = p1*f1/(p1-f1)
    p2 = q1+f2
    q2 = p2*f2/(p2-f2)

    M = q2/p2

    Stot = M*S1
    Osize = p1+q1+f2+q2
    L.append([p1,M,Stot,Osize])
    print ('p1=',p1,'; q1=',q1,' ; q2=',q2, ' ; M =', M)
    print ('FOI=',M*S1, ' Overall size=',p1+q1+f2+q2)

A = np.array(L)
print (A.shape)
fig,ax = plt.subplots(1,3,figsize=(18,4))
ax[0].plot(A[:,0],A[:,1])
ax[0].set_title('Magnific')
ax[0].set_xlabel('p1 [mm]')
ax[0].set_ylabel('Mag')

ax[1].plot(A[:,0],A[:,2])
ax[1].set_title('Field', y=0.8, va="top")
ax[1].set_xlabel('p1 [mm]')
ax[1].set_ylabel('FOI [mm]')

ax[2].plot(A[:,0],A[:,3])
ax[2].set_title('Overall size', y=0.8, va="top")
ax[2].set_xlabel('p1 [mm]')
ax[2].set_ylabel('FOI [mm]')

plt.tight_layout()

plt.show()