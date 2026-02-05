# -*- coding: utf-8 -*-
"""
Created on Tue Mar 29 23:08:05 2022

@author: G
"""
import numpy as np
import matplotlib.pyplot as plt

PHI = -1*np.pi

phi0 = 10*np.pi

phi = np.linspace(-phi0,phi0,3000)

y = 1
for n in np.arange(1,10):
    y=y+2*np.cos((2*n)*phi)


y2 = 0
for n in np.arange(0,10):
    y2=y2+2*np.cos((2*n+1)*phi)


def sinc(p):
#    p = max(0.0000000000001)
    return (np.sin(p)/p)

kp = phi
i=0
S = np.zeros(y.shape)
for x in kp:
    S[i] = sinc(x)
    i=i+1

plt.figure()
plt.plot(phi/np.pi,y,phi/np.pi,y2,phi/np.pi,20*S)

E = S*(y + np.exp(1j*PHI)*y2)

plt.figure()
plt.plot(kp/np.pi,np.abs(E)**2)

plt.show()
