'''
- ODE formulation that will use stiff BDF solver
- the outputs of C_A and C_C will be the "true" values
- the input to the PINN Model will be C_A and C_C with gaussian noise
'''
def robertson_ODE(t, state , k1, k2, k3):
    C_A=state[0]
    C_B=state[1]
    C_C=state[2]

    r_1=k1*C_A
    r_2=k2*C_B**2
    r_3=k3*C_B*C_C

    dCA_dt=-r_1+r_3
    dCB_dt=r_1-r_2-r_3
    dCC_dt=r_2

    return dCA_dt, dCB_dt, dCC_dt