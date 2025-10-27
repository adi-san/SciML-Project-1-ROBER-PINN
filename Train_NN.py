from PINN_Class_And_Funcs import *
import pandas as pd

if torch.cuda.is_available():
    device = torch.device('cuda')
    print(f"Using CUDA GPU: {torch.cuda.get_device_name()}")
elif torch.backends.mps.is_available():
    device = torch.device('mps')
    print("Using Apple Metal Performance Shaders (MPS)")
else:
    device = torch.device('cpu')
    print("Using CPU")
print(f"Using device: {device}")

k1=0.04
k2=3*10**7
k3=10**4

epochs=5000
physics_weight=10
IC_weight=100

def train_pinn_soft(model, t_data, C_A_data, C_C_data, epochs=epochs, lr=0.0001, w_A=physics_weight, w_C=physics_weight, w_A_IC=IC_weight, w_C_IC=IC_weight):

    """Trains the PINN using the soft constraint method."""
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Collocation points
    n_interior = 100
    t_interior = 100*torch.rand(n_interior, 1, device=device)
    print(t_interior.shape)
    # Initial points
    t_init = torch.tensor([[0.0]], device=device)
    # data points

    print(f"\n--- Training Soft-Constraint PINN (weight for C_A = {w_A}) --- weight for C_C = {w_C}) ---")
    print(f"\n---Data points: {len(t_data)}, Collocation points: {n_interior}")
    losses = {'total': [],'data': [] , 'ode': [], 'ICs': []}
    pbar = tqdm(range(epochs), desc="Training Soft-Constraint PINN", ncols=100)

    for epoch in pbar:
        optimizer.zero_grad()
        # thermal_diffusivity=0.5
        # Compute losses
        C_A_pred, C_C_pred = model(t_data)[:,0],model(t_data)[:,1]

        # Data loss: how well do we fit the measurements?
        residual_C_A_data=C_A_pred-C_A_data
        residual_C_C_data=C_C_pred-C_C_data

        loss_data_CA=torch.mean(residual_C_A_data**2)
        loss_data_CC=torch.mean(residual_C_C_data**2)
        # =torch.mean(residual_C_A_data**2+residual_C_C_data**2)
        loss_data=(loss_data_CA+loss_data_CC)


        # Physics loss: how well do we satisfy the ODE?
        loss_ode = ode_loss(model, t_interior, k1, k2, k3, w_A, w_C, True)
        loss_IC = IC_loss(model, t_init, w_A_IC, w_C_IC)

        # Total loss
        total_loss = loss_data*0 + loss_ode +  loss_IC

        # Backpropagation
        total_loss.backward()
        optimizer.step()

        # Store and display losses
        losses['total'].append(total_loss.item())
        losses['data'].append(total_loss.item())
        losses['ode'].append(loss_ode.item())
        losses['ICs'].append(loss_IC.item())
        pbar.set_postfix({
            'Loss': f'{total_loss.item():.2e}',
            'Data': f'{loss_data.item():.2e}',
            'ODE': f'{loss_ode.item():.2e}',
            'IC': f'{loss_IC.item():.2e}'
        })
    pbar.close()
    return model, losses

def train_pinn_soft_no_mb(model, t_data, C_A_data, C_C_data, epochs=epochs, lr=0.0001, w_A=physics_weight, w_C=physics_weight, w_A_IC=IC_weight, w_C_IC=IC_weight):

    """Trains the PINN using the soft constraint method."""
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Collocation points
    n_interior = 100
    t_interior = 100*torch.rand(n_interior, 1, device=device)
    print(t_interior.shape)
    # Initial points
    t_init = torch.tensor([[0.0]], device=device)
    # data points

    print(f"\n--- Training Soft-Constraint PINN (weight for C_A = {w_A}) --- weight for C_C = {w_C}) ---")
    print(f"\n---Data points: {len(t_data)}, Collocation points: {n_interior}")
    losses = {'total': [],'data': [] , 'ode': [], 'ICs': []}
    pbar = tqdm(range(epochs), desc="Training Soft-Constraint PINN", ncols=100)

    for epoch in pbar:
        optimizer.zero_grad()
        # thermal_diffusivity=0.5
        # Compute losses
        C_A_pred, C_C_pred = model(t_data)[:,0],model(t_data)[:,1]


        # Data loss: how well do we fit the measurements?
        residual_C_A_data=C_A_pred-C_A_data
        residual_C_C_data=C_C_pred-C_C_data

        loss_data_CA=torch.mean(residual_C_A_data**2)
        loss_data_CC=torch.mean(residual_C_C_data**2)
        # =torch.mean(residual_C_A_data**2+residual_C_C_data**2)
        loss_data=(loss_data_CA+loss_data_CC)


        # Physics loss: how well do we satisfy the ODE?
        loss_ode = ode_loss(model, t_interior, k1, k2, k3, w_A, w_C,False)
        loss_IC = IC_loss(model, t_init, w_A_IC, w_C_IC)

        # Total loss
        total_loss = loss_data*0 + loss_ode +  loss_IC

        # Backpropagation
        total_loss.backward()
        optimizer.step()

        # Store and display losses
        losses['total'].append(total_loss.item())
        losses['data'].append(total_loss.item())
        losses['ode'].append(loss_ode.item())
        losses['ICs'].append(loss_IC.item())
        pbar.set_postfix({
            'Loss': f'{total_loss.item():.2e}',
            'Data': f'{loss_data.item():.2e}',
            'ODE': f'{loss_ode.item():.2e}',
            'IC': f'{loss_IC.item():.2e}'
        })
    pbar.close()
    return model, losses



df=pd.read_csv("C:/Users/adity/OneDrive/Desktop/CE397 Project 1 Stiff PINN/analytical_solution.csv")
df_noisy_0_01=pd.read_csv("C:/Users/adity/OneDrive/Desktop/CE397 Project 1 Stiff PINN/noisy_msmts_sigma_0.05.csv")

torch.manual_seed(42)
np.random.seed(42)

t_test_np=df['time'].to_numpy()
C_A_true_np=df['C_A'].to_numpy()
C_C_true_np=df['C_C'].to_numpy()

# C_A_true_np=df_noisy_0_01['C_A'].to_numpy()
# C_C_true_np=df_noisy_0_01['C_C'].to_numpy()

# C_A_true_tensor=C_A_true_np
# C_C_true_tensor=


t_test = torch.tensor(t_test_np.reshape(-1, 1), dtype=torch.float32).to(device)
C_A_data=torch.tensor(C_A_true_np.reshape(-1, 1), dtype=torch.float32).to(device)
C_C_data=torch.tensor(C_C_true_np.reshape(-1, 1), dtype=torch.float32).to(device)

t_data=t_test

# print(t_test)

# Instantiate and train the soft-constraint model
model_config = ModelConfig(
    input_dim=1,
    hidden_layers=[128, 128, 128],
    output_dim=2,
    activation=nn.GELU()
    )
pinn_soft = PINN(model_config).to(device)
pinn_soft_trained, losses_soft = train_pinn_soft(pinn_soft,t_data,C_A_data,C_C_data)

# Get predictions
pinn_soft_trained.eval()

pinn_soft_no_mb = PINN(model_config).to(device)
pinn_soft_trained_no_mb, losses_soft_no_mb = train_pinn_soft_no_mb(pinn_soft_no_mb,t_data,C_A_data,C_C_data)

pinn_soft_trained_no_mb.eval()

with torch.no_grad():
    pred_soft = pinn_soft_trained(t_test).cpu().numpy()
    pred_soft_no_mb = pinn_soft_trained_no_mb(t_test).cpu().numpy()

C_A_pred=pred_soft[:,0]
C_C_pred=pred_soft[:,1]

C_A_pred_no_mb=pred_soft_no_mb[:,0]
C_C_pred_no_mb=pred_soft_no_mb[:,1]
# print(C_A_pred)

# Plot results for the soft-constraint model
plt.figure(figsize=(10, 6))
plt.plot(t_test_np, C_A_true_np, 'k-', label='C_A Solution', linewidth=3)
plt.plot(t_test_np, C_A_pred, 'k--', label='C_A PINN', linewidth=2.5)
plt.plot(t_test_np, C_A_pred_no_mb, 'k:', label='C_A PINN No MB', linewidth=2.5)
plt.plot(t_test_np, C_C_true_np, 'b-', label='C_C Solution', linewidth=3)
plt.plot(t_test_np, C_C_pred, 'b--', label='C_C PINN', linewidth=2.5)
plt.plot(t_test_np, C_C_pred_no_mb, 'b:', label='C_C PINN No MB', linewidth=2.5)

plt.title('Soft Constraint PINN No Data Loss Considered vs. Analytical Solution for ROBER')
plt.xlabel('Time')
# plt.xscale('log')
plt.ylabel('Concentration')
plt.legend()
plt.grid(True, alpha=0.5)
plt.show()

epochs=range(1,len(losses_soft['total'])+1)
plt.plot(epochs,losses_soft['total'],'b', label='Total')
plt.plot(epochs,losses_soft['data'],'k', label='Data')
plt.plot(epochs,losses_soft['ode'],'r', label='ODE')
plt.plot(epochs,losses_soft['ICs'],'g', label='ICs')

plt.xscale('log')
plt.yscale('log')
plt.xlabel('epoch')
plt.ylabel('loss')
plt.legend()
plt.show()