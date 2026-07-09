import torch
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

# Constants to avoid polluting the namespace
PARAMS = {
    "target_std": 0.3, 
    "target_scale": 4.0, 
    "scale": 7.0
}

import matplotlib.pyplot as plt
from src.distributions import GaussianMixture, MoonsDistribution, SpiralDistribution

dist_gaussian = GaussianMixture.symmetric_2D(nmodes=8, std=0.3, scale=4.0).to(device)
dist_moons = MoonsDistribution(noise=0.1).to(device)
dist_spiral = SpiralDistribution(turns=2.0, noise=0.1).to(device)


def plot_dataset_density(dist, ax, title, scale=7.0, bins=300):
    """
    Evalúa la log_density de la distribución en un grid y dibuja un heatmap.
    """
    x = torch.linspace(-scale, scale, bins)
    y = torch.linspace(-scale, scale, bins)
    X, Y = torch.meshgrid(x, y, indexing='xy')
    
    grid_points = torch.stack([X.flatten(), Y.flatten()], dim=1).to(device)

    with torch.no_grad():
        log_prob = dist.log_density(grid_points)
        prob = torch.exp(log_prob).view(bins, bins).cpu().numpy()
        
    im = ax.imshow(prob, origin='lower', extent=[-scale, scale, -scale, scale], cmap=plt.get_cmap('Blues'))
    ax.set_title(title, fontsize=18, pad=15)
    ax.set_xticks([])
    ax.set_yticks([])
    
    return im

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

plot_dataset_density(dist_gaussian, axes[0], "")
plot_dataset_density(dist_moons, axes[1], "")
plot_dataset_density(dist_spiral, axes[2], "")

plt.tight_layout()
plt.show()

from src.distributions import GaussianMixture, MoonsDistribution, SpiralDistribution
from src.schedulers import LinearAlpha, SquareRootBeta
from src.core import GaussianConditionalProbabilityPath

for dist in ["gaussian", "moons", "spiral"]:

    if dist == "spiral":
        p_data = SpiralDistribution(turns=2.0, noise=0.05).to(device)

    elif dist == "moons":
        p_data = MoonsDistribution(noise=0.1).to(device)

    else: # si no es spiral o moons -> gaussian
        p_data = GaussianMixture.symmetric_2D(
            nmodes=8, 
            std=PARAMS["target_std"], 
            scale=PARAMS["target_scale"]
        ).to(device)


    path = GaussianConditionalProbabilityPath(
        p_data=p_data, 
        alpha=LinearAlpha(),
        beta=SquareRootBeta()
    ).to(device)


    from src.model import MLPVectorField, MLPScore
    from src.trainer import ConditionalFlowMatchingTrainer, ConditionalScoreMatchingTrainer

    # FLOW MATCHING
    flow_model = MLPVectorField(dim=2, hiddens=[64, 64, 64, 64]).to(device) # los dos modelos son el mismo
    trainer_fm = ConditionalFlowMatchingTrainer(path, flow_model)


    # SCORE MATCHING
    score_model = MLPScore(dim=2, hiddens=[64, 64, 64, 64]).to(device) # los dos modelos son el mismo
    trainer_sm = ConditionalScoreMatchingTrainer(path, score_model)

    # Entrenamiento

    print("Entrenamiento modelo Flow Matching...")
    _ = trainer_fm.train(num_steps=3000, device=device, lr=1e-3, batch_size=1000)

    print("Entrenamiento modelo Score Matching...")
    _ = trainer_sm.train(num_steps=3000, device=device, lr=1e-3, batch_size=1000)

    # Generación de trayectorias

    from src.core import LearnedVectorFieldODE, LangevinFlowSDE
    from src.simulator import EulerSimulator, EulerMaruyamaSimulator

    num_samples = 2_500 
    num_timesteps = 300
    sigma_sde = 1.5 # Sigma para el SDE de Score Matching

    # Ruido inicial compartido
    x0 = path.p_simple.sample(num_samples).to(device)
    ts = torch.linspace(0.0, 1.0, num_timesteps).view(1,-1,1).expand(num_samples,-1,1).to(device)

    # Simulación Flow Matching
    print("Simulando trayectorias Flow Matching")
    ode_fm = LearnedVectorFieldODE(flow_model)
    simulator_fm = EulerSimulator(ode_fm)
    xts_fm = simulator_fm.simulate_with_trajectory(x0, ts)

    # Simulación Score Matching
    print("Simulando trayectorias Score Matching (SDE)")
    sde_sm = LangevinFlowSDE(flow_model, score_model, sigma_sde)
    simulator_sm = EulerMaruyamaSimulator(sde_sm)
    xts_sm = simulator_sm.simulate_with_trajectory(x0, ts)
 
    # Ahora vamos a calcular dos métricas: una de curvatura y la Wasserstein para comprobar que el entrenamiento ha sido efectivo.

    import pandas as pd
    import ot  # Librería POT (Python Optimal Transport) para Wasserstein
    from scipy.stats import gaussian_kde
    from scipy.special import kl_div

    def compute_straightness(xts): # Métrica de curvatura
        """
        Calcula longitud de arco / distancia en línea recta de cada trayectoria (en xts se almacenan las trayectorias).
        Luego devuelve la media, desviación estándar, el máximo y el mínimo de las métricas calculadas para cada trayectoria.
        """
        steps = xts[:, 1:, :] - xts[:, :-1, :] # (bs, nts-1, dim)
        arc_lengths = torch.sum(torch.norm(steps, dim=-1), dim=1) # (bs,)
        endpoint_distances = torch.norm(xts[:, -1, :] - xts[:, 0, :], dim=-1) # (bs,)
        
        straightness = arc_lengths / (endpoint_distances + 1e-6)

        q = torch.tensor([0.25, 0.50, 0.75], device=straightness.device)
        percentiles = torch.quantile(straightness, q)
        
        return {
            "mean": straightness.mean().item(),
            "std": straightness.std().item(),
            "max": straightness.max().item(),
            "min": straightness.min().item(),
            "p25": percentiles[0].item(),
            "median": percentiles[1].item(),
            "p75": percentiles[2].item()
        }

    def compute_wasserstein_distance(xts, p_data, num_samples):
        """
        Calcula la distancia Wasserstein-2 entre el último paso de la trayectoria 
        y muestras reales de la distribución objetivo.
        """
        # Extraemos el último paso de la trayectoria (el resultado generado)
        gen_samples = xts[:, -1, :].detach().cpu().numpy()
        
        # Muestreamos de la distribución objetivo real
        target_samples = p_data.sample(num_samples).detach().cpu().numpy()
        
        # Pesos uniformes para ambas distribuciones
        weights_gen = np.ones((len(gen_samples),)) / len(gen_samples)
        weights_tar = np.ones((len(target_samples),)) / len(target_samples)
        
        # Matriz de coste (Distancia Euclídea al cuadrado para Wasserstein-2)
        cost_matrix = ot.dist(gen_samples, target_samples, metric='sqeuclidean')
        
        # Cálculo de la métrica
        w2_dist = ot.emd2(weights_gen, weights_tar, cost_matrix)
        
        return w2_dist

    def compute_kl_divergence(xts, p_data, num_samples):
        """
        Estima la divergencia KL entre la distribución generada y la objetivo
        usando Kernel Density Estimation (KDE).
        """
        # Extraemos las muestras finales (endpoint) de las trayectorias generadas
        gen_samples = xts[:, -1, :].detach().cpu().numpy()
        # Muestreamos de la distribución objetivo real
        target_samples = p_data.sample(num_samples).detach().cpu().numpy()
        
        # Definir una rejilla (grid) 2D común donde evaluar ambas densidades
        all_data = np.vstack([gen_samples, target_samples])
        min_x, max_x = all_data[:, 0].min() - 1, all_data[:, 0].max() + 1
        min_y, max_y = all_data[:, 1].min() - 1, all_data[:, 1].max() + 1
        
        x = np.linspace(min_x, max_x, 100)
        y = np.linspace(min_y, max_y, 100)
        X, Y = np.meshgrid(x, y)
        grid_coords = np.vstack([X.ravel(), Y.ravel()])
        
        # Estimar densidades con KDE
        kde_gen = gaussian_kde(gen_samples.T)
        kde_tar = gaussian_kde(target_samples.T)
        
        pdf_gen = kde_gen(grid_coords)
        pdf_tar = kde_tar(grid_coords)
        
        # Normalizar para que sumen 1 (requisito para KL)
        pdf_gen /= pdf_gen.sum()
        pdf_tar /= pdf_tar.sum()
        
        # Calcular KL (sumar KL de cada punto en el grid)
        kl = np.sum(kl_div(pdf_gen + 1e-10, pdf_tar + 1e-10))
        
        return kl

    # Estadísticas de curvatura
    straightness_fm = compute_straightness(xts_fm)
    straightness_sm = compute_straightness(xts_sm)

    # Distancia Wasserstein
    w2_fm = compute_wasserstein_distance(xts_fm, p_data, num_samples)
    w2_sm = compute_wasserstein_distance(xts_sm, p_data, num_samples)

    # Kullback-Leibler
    kl_fm = compute_kl_divergence(xts_fm, p_data, num_samples)
    kl_sm = compute_kl_divergence(xts_sm, p_data, num_samples)

    data = {
        "Modelo": ["@FM", "@SM"],
        "Curvatura media": [f"{straightness_fm['mean']:.4f}", f"{straightness_sm['mean']:.4f}"],
        "Curvatura desv": [f"{straightness_fm['std']:.4f}",  f"{straightness_sm['std']:.4f}"],
        "Curvatura máx": [f"{straightness_fm['max']:.4f}", f"{straightness_sm['max']:.4f}"],
        "Curvatura mín": [f"{straightness_fm['min']:.4f}", f"{straightness_sm['min']:.4f}"],
        "Percentil 25": [f"{straightness_fm['p25']:.4f}", f"{straightness_sm['p25']:.4f}"],
        "Mediana": [f"{straightness_fm['median']:.4f}", f"{straightness_sm['median']:.4f}"],
        "Percentil 75": [f"{straightness_fm['p75']:.4f}", f"{straightness_sm['p75']:.4f}"],
        "Wasserstein": [f"{w2_fm:.4f}", f"{w2_sm:.4f}"],
        "Kullback-Leibler": [f"{kl_fm:.4f}", f"{kl_sm:.4f}"]
    }

    df_results = pd.DataFrame(data)

    print("\n=== Resultados del Experimento: ===")
    # display(df_results)

    df_results.to_csv(f"results_{dist}.csv", index=False)

    # Visualización

    import matplotlib.pyplot as plt
    from src.utils import imshow_density

    x_bounds = [-PARAMS["scale"], PARAMS["scale"]]
    y_bounds = [-PARAMS["scale"], PARAMS["scale"]]

    fig, axes = plt.subplots(1, 2, figsize=(20, 10))

    # --- Plot Flow Matching ---
    ax = axes[0]
    ax.set_title(f"Flow Matching (ODE)\nCurvatura promedio = {straightness_fm['mean']:.3f}", fontsize=20)
    ax.set_xlim(*x_bounds)
    ax.set_ylim(*y_bounds)
    ax.set_xticks([])
    ax.set_yticks([])

    # Fondos de densidad
    imshow_density(density=path.p_simple, x_bounds=x_bounds, y_bounds=y_bounds, bins=200, ax=ax, vmin=-10, alpha=0.25, cmap=plt.get_cmap('Reds'), device=device)
    imshow_density(density=path.p_data, x_bounds=x_bounds, y_bounds=y_bounds, bins=200, ax=ax, vmin=-10, alpha=0.25, cmap=plt.get_cmap('Blues'), device=device)

    # Dibujar trayectorias FM
    for traj_idx in range(num_samples // 10):
        ax.plot(xts_fm[traj_idx, :, 0].detach().cpu(), xts_fm[traj_idx, :, 1].detach().cpu(), alpha=0.3, color='#2c3e50', linewidth=1.5)
    ax.scatter(xts_fm[:num_samples//10, 0, 0].detach().cpu(), xts_fm[:num_samples//10, 0, 1].detach().cpu(), color='red', s=15, zorder=5, label='Ruido Inicial')
    ax.scatter(xts_fm[:num_samples//10, -1, 0].detach().cpu(), xts_fm[:num_samples//10, -1, 1].detach().cpu(), color='blue', s=15, zorder=5, label='Dato Generado')
    ax.legend(fontsize=14)

    # --- Plot Score Matching ---
    ax = axes[1]
    ax.set_title(f"Score Matching (SDE)\nCurvatura promedio = {straightness_sm['mean']:.3f}", fontsize=20)
    ax.set_xlim(*x_bounds)
    ax.set_ylim(*y_bounds)
    ax.set_xticks([])
    ax.set_yticks([])

    imshow_density(density=path.p_simple, x_bounds=x_bounds, y_bounds=y_bounds, bins=200, ax=ax, vmin=-10, alpha=0.25, cmap=plt.get_cmap('Reds'), device=device)
    imshow_density(density=path.p_data, x_bounds=x_bounds, y_bounds=y_bounds, bins=200, ax=ax, vmin=-10, alpha=0.25, cmap=plt.get_cmap('Blues'), device=device)

    # Dibujar trayectorias SM
    for traj_idx in range(num_samples // 10):
        ax.plot(xts_sm[traj_idx, :, 0].detach().cpu(), xts_sm[traj_idx, :, 1].detach().cpu(), alpha=0.3, color='#2c3e50', linewidth=1.0)
    ax.scatter(xts_sm[:num_samples//10, 0, 0].detach().cpu(), xts_sm[:num_samples//10, 0, 1].detach().cpu(), color='red', s=15, zorder=5)
    ax.scatter(xts_sm[:num_samples//10, -1, 0].detach().cpu(), xts_sm[:num_samples//10, -1, 1].detach().cpu(), color='blue', s=15, zorder=5)

    plt.savefig(f'exp1_{dist}.png', dpi=300, bbox_inches='tight')
