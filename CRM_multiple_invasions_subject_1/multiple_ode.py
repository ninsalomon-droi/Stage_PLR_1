import numpy as np
from MCRM_pack import MCRM_tools as mcrm 
from MCRM_pack import MCRM_models as model
from MCRM_pack import sampling_under_constraint as spl
import argparse
import matplotlib.pyplot as plt
from math import *
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from scipy.stats import norm
import sys

def build_parser():
    parser = argparse.ArgumentParser(
                    prog='Multiple_Invasion_by_ODE',
                    description='Do multiple invasions with a MCRM model. The computation is doing by integrating ODE.')
    parser.add_argument("--num_resources", type=int, default=60)
    parser.add_argument("--num_species", type=int, default=30)
    parser.add_argument("--num_systems", type=int, default=640)
    parser.add_argument("--num_invasions", type=int, default=1)    
    parser.add_argument("--N_threshold", type=float, default=1e-3)
    parser.add_argument("--R_threshold", type=float, default=1e-9)
    parser.add_argument("--type_model", default="MCRM_model", choices=["MCRM_model", "MCRM_model_as_GLV"])

    # Exemples
    #parser.add_argument('filename')  
    #g.add_argument("--num-species", type=int, default=20)
    return parser

### UNCHANGED PARAMS ###
num_invaders = 1
C_mean=1
C_std_dev=0.5
rho=1
m_mean=1
m_std_dev=0.1
K_mean=2
K_std_dev=0.1
deltam_mean = 0
deltam_std_dev = 0

Q_mean=0
Q_std_dev=0.1

Q_rho=0.5
c = 0.1

# /!\ bien vérifier l'ordre
def generate_model_params(num_species, num_resources, C_mean, C_std_dev, rho, Q_mean, Q_std_dev, Q_rho, m_mean, m_std_dev, K_mean, K_std_dev):
    """
    Function that produces parameters for the MCRM model

    Returns : 
        - Preferences Matrix C: C_ialpha --> N (C_mean / num_resources,  C_std_dev / sqrt(num_resources))
        - Mortality rate vector m : m_i --> N (m_mean, u_std_dev)
        - Alterations matrix E : E_ialpha --> different of C if rho =! 1
        - Exchange rates matrix Q : Q = Q_S + Q_A 
          where Q_S, Q_A --> N (Q_mean,  Q_std_dev), Q_S is symetric and Q_A antisymetric
        - Resources capacity vector K : K_alpha --> N (K_mean, K_std_dev)
    """
    zero_mean_c = C_std_dev * np.random.normal(0, 1, (num_species, num_resources)) / np.sqrt(num_resources)
    C = C_mean/num_resources + zero_mean_c
    m = np.random.normal(m_mean, m_std_dev,num_species)
    E = mcrm.generate_E(C_mean, C_std_dev, num_species, num_resources, rho, zero_mean_c)
    mu_tilde, sigma_tilde, rho_tilde = compute_tilde_parameters(Q_mean, Q_std_dev, Q_rho, c, num_resources)
    mask = np.random.rand(num_resources, num_resources) < c
    q = np.random.normal(mu_tilde, sigma_tilde, (num_resources, num_resources)); q_a = np.random.normal(mu_tilde, sigma_tilde, (num_resources, num_resources))
    S = np.tril(q) + np.tril(q, -1).T
    A = np.tril(q_a) - np.tril(q_a, -1).T
    Theta = np.sqrt(rho_tilde) * S + np.sqrt(1 - rho_tilde) * A
    Theta_tilde = mask * Theta
    Q = np.eye(num_resources) + Theta_tilde
    K = np.random.normal(K_mean, K_std_dev,num_resources)
    return C, m, E, K, Q

def signe_triangle(n):
    alpha = np.arange(n)[:, None]
    beta = np.arange(n)[None, :]
    return np.where(alpha >= beta, 1.0, -1.0)

def compute_tilde_parameters(mu, sigma, rho, c, n_R):
    s= signe_triangle(n_R)
    m = mu * (np.sqrt(rho) + np.sqrt(1 - rho) * s)
    cond_sigma = c * sigma**2 - (1-c) * np.max(np.abs(m))**2
    if cond_sigma <= 0 :
        print("Condition on sigma false")
        print("Condition sigma:", cond_sigma)
        sys.exit(1)      # 0 = succès, autre valeur = erreur
    #m_tilde = m / c
    sigma_tilde = np.sqrt((sigma**2 - (1 - c) * m**2 / c) / c)
    K = (1 - c) * m * m.T / (c * sigma_tilde * sigma_tilde.T)
    cond_K = np.max(np.abs(2*rho-1-K)) - c
    if cond_K > 0 :
        print("Condition on K false")
        print("Condition on K:", cond_K)
        sys.exit(1)
    rho_tilde = (2 * rho - 1 + c - K) / (2 * c) # hors diagonale
    mu_tilde = m / (c * (np.sqrt(rho_tilde) + np.sqrt(1 - rho_tilde) * s))
    return mu_tilde, sigma_tilde, rho_tilde


# à généraliser pour E_I diff de C_I
def sample_pos_fitness_invader(num_invaders, num_resources, C_mean, C_std_dev, m_mean, m_std_dev, oldRs):
    continue_sampling = True
    mask = oldRs > 0
    R_act = oldRs[mask]
    print("Search an invader")
    while continue_sampling:
        #C_I, m_I, E_I, _, _ = generate_model_params(num_invaders, num_resources, C_mean, C_std_dev, rho, Q_mean, Q_std_dev, Q_rho, m_mean, m_std_dev,K_mean, K_std_dev) # order check
        C_I = np.random.normal(C_mean / num_resources, C_std_dev / sqrt(num_resources), size=num_resources)
        m_I = np.random.normal(m_mean, m_std_dev,num_invaders)
        w = (C_std_dev / sqrt(num_resources)) * R_act
        c = m_I - sum((C_mean / num_resources) * R_act)
        Z = spl.algorithm_2_for_biggest(w, c)
        C_I[mask] = (C_std_dev / sqrt(num_resources) * Z) + (C_mean / num_resources)
        if C_I @ oldRs - m_I > 0:
            continue_sampling = False
    print("Invader found")
    C_I = C_I.reshape(num_invaders, -1)
    return C_I, m_I, C_I

def survivors_parameters(N_Sbool, R_Sbool, params_N, params_R, params_N_and_R):
    if not isinstance(params_N, tuple) or not isinstance(params_R, tuple) or not isinstance(params_N_and_R, tuple):
        raise TypeError("params have to be tuple")
    new_params_N = tuple(x[N_Sbool] for x in params_N)
    new_params_R = tuple(x[R_Sbool] for x in params_R)
    new_params_N_and_R = tuple(x[N_Sbool][:, R_Sbool] for x in params_N_and_R)
    return new_params_N, new_params_R, new_params_N_and_R

#ss = steady state
def statistics_epoch(C, m, K, Q, E, N_ss, R_ss):
    # general fitness 
    U = C @ K
    U_mean = U.mean()
    U_std = U.std()
    # p_inv
    N_R = len(R_ss)
    p_inv = 1 - norm.cdf(0, loc=(C_mean / N_R) * R_ss.sum() - m_mean, scale=np.sqrt((C_std_dev**2 / N_R) * (R_ss**2).sum() + m_std_dev**2))

    # eigen values
    D = Q @ R_ss + E.T @ N_ss
    Delta = np.diag(D**2 / K)
    J_ss = - np.diag(N_ss) @ C @ np.linalg.solve(Delta + Q, E.T)
    eig = np.linalg.eigvals(J_ss)

    return (U, U_mean, U_std, eig, p_inv)


def multiples_invasions(n_sys, n_spe, n_res, n_invasions, n_invaders, N_threshold, R_threshold, type_model):
    results = []
    for s in range(n_sys):
        print("System", s)
        # System initialization
        initial_state = np.random.rand(n_spe + n_res)
        C, m, E, K, Q = generate_model_params(n_spe,n_res, C_mean, C_std_dev, rho, Q_mean, Q_std_dev, Q_rho, 
                                              m_mean, m_std_dev, K_mean, K_std_dev)
        sol = mcrm.MCRM_simulator(initial_state,n_spe, type_model, (C, m, E, K, Q))
        oldN, oldR = sol.y[:n_spe].T[-1], sol.y[n_spe:].T[-1]

        # eigenvalues at initialization (on survivors only)
        N_S0, R_S0 = oldN > N_threshold, oldR > R_threshold
        (m0, N0), (K0, R0), (C0, E0) = survivors_parameters(N_S0, R_S0, (m, oldN), (K, oldR), (C, E))
        Q0 = Q[R_S0][:, R_S0]
        eig_init = statistics_epoch(C0, m0, K0, Q0, E0, N0, R0)[3]

        history = []
        for inv in range(n_invasions):
            print("Invasion", inv)
            # Sbool
            N_Sbool, R_Sbool = np.asarray(oldN > N_threshold), np.asarray(oldR > R_threshold)
            print("Nb species :", N_Sbool.sum(), "|", "Nb resources :", R_Sbool.sum())
            n_spe_s, n_res_s = N_Sbool.sum(), R_Sbool.sum()

            # surviving_parameters 
            (ms, oldNs), (Ks, oldRs), (Cs, Es) = survivors_parameters(N_Sbool, R_Sbool, (m, oldN), (K, oldR), (C, E))
            Qs = Q[R_Sbool][:, R_Sbool]

            # (num_invaders, num_resources, C_mean, C_std_dev, m_mean, m_std_dev, oldRs)
            C_I, m_I, E_I = sample_pos_fitness_invader(n_invaders, n_res_s, C_mean, C_std_dev, m_mean, m_std_dev, oldRs)
            delta_m = np.random.normal(deltam_mean, deltam_std_dev, n_spe_s)
            new_n_spe = n_spe_s + n_invaders
            C_new, E_new, m_new = mcrm.consumer_invasion(Cs,Es,C_I,E_I,ms + delta_m,m_I)
            new_initial_state = np.concatenate((oldNs, np.full(n_invaders, 1e-3), oldRs))

            # compute new solution
            new_sol = mcrm.MCRM_simulator(new_initial_state,new_n_spe, type_model, (C_new,m_new,E_new,Ks,Qs)) 
            newN, newR = new_sol.y[:new_n_spe].T[-1], new_sol.y[new_n_spe:].T[-1]

            invasion_history = {
                "N_before": oldNs, "R_before": oldRs,
                "N_after": newN,   "R_after": newR,
                "t": new_sol.t,
                "traj_N": new_sol.y[:new_n_spe],
                "traj_R": new_sol.y[new_n_spe:],
            }

            # objects for new cycle
            N_keep, R_keep = np.asarray(newN > N_threshold), np.asarray(newR > R_threshold)
            Q = Qs[R_keep][:, R_keep]
            (m, oldN), (K, oldR), (C, E) = survivors_parameters(N_keep, R_keep, (m_new, newN), (Ks, newR), (C_new, E_new))

            # compute used stats
            (U, U_mean, U_std, eig, p_inv) = statistics_epoch(C, m, K, Q, E, oldN, oldR)
            invasion_history.update({
                "N_present_spe": len(oldN),
                "R_present": len(oldR),
                "general_fitness": U,
                "gen_fit_mean": U_mean,
                "gen_fit_std": U_std,
                "eigenvalues": eig,
                "invasion_proba": p_inv
            })
            history.append(invasion_history)
        results.append({"history": history, "eig_init": eig_init})
    return results

def plot_stat(stat, epoch, stat_label, title, color="blue", size=50, alpha=0.7, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(epoch, stat, c=color, s=size, alpha=alpha, edgecolors="white")

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("epochs")
    ax.set_ylabel(stat_label)
    ax.grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    
    if save_path:
        save_path = save_path.rsplit(".", 1)[0] + ".pdf"
        plt.savefig(save_path, format="pdf")

    plt.show()

        
def plot_time_series(history, N_threshold, R_threshold, n_inv, save_path=None):
    plt.rcParams["axes.grid"] = False
    fig, (axN, axR) = plt.subplots(1, 2, figsize=(12, 4))
    t_offset = 0.0

    # un bucket par catégorie : listes de segments (n_points, 2)
    segN = {"res": [], "inv": [], "ext": []}
    segR = {"alive": [], "ext": []}
    vlines = []

    for k, inv in enumerate(history):
        t = inv["t"] + t_offset
        N_traj, R_traj = inv["traj_N"], inv["traj_R"]
        n_spe = N_traj.shape[0]

        # Espèces
        alive_N = inv["N_after"] > N_threshold
        for i, y in enumerate(N_traj):
            seg = np.column_stack((t, y))
            if not alive_N[i]:
                segN["ext"].append(seg)
            elif i >= n_spe - n_inv:
                segN["inv"].append(seg)
            else:
                segN["res"].append(seg)

        # Ressources
        alive_R = inv["R_after"] > R_threshold
        for j, y in enumerate(R_traj):
            seg = np.column_stack((t, y))
            (segR["alive"] if alive_R[j] else segR["ext"]).append(seg)

        if k > 0:
            vlines.append(t_offset)

        t_offset = t[-1]

    # Les éteints en premier (dessous), puis résidents, puis invaders
    styles_N = [("ext", "lightgray", "--"), ("res", "tab:blue", "-"), ("inv", "tab:red", "-")]
    for key, color, ls in styles_N:
        if segN[key]:
            axN.add_collection(LineCollection(segN[key], colors=color, linestyles=ls, linewidths=1))

    styles_R = [("ext", "lightgray", "--"), ("alive", "tab:green", "-")]
    for key, color, ls in styles_R:
        if segR[key]:
            axR.add_collection(LineCollection(segR[key], colors=color, linestyles=ls, linewidths=1))

    # Séparations entre invasions (une seule collection par axe)
    for ax in (axN, axR):
        ax.vlines(vlines, *ax.get_ylim(), colors="k", linestyles=":", linewidths=0.8)
        ax.autoscale()          # add_collection n'ajuste pas les limites
        ax.grid(False, which="both", axis="both")

    axN.set(xlabel="Time", ylabel="Species abundance", title="Species")
    axR.set(xlabel="Time", ylabel="Resource abundance", title="Resources")

    axN.legend(handles=[
        Line2D([0], [0], color="tab:blue", label="Surviving species"),
        Line2D([0], [0], color="tab:red", label="Surviving invader(s)"),
        Line2D([0], [0], color="lightgray", ls="--", label="Extinct"),
    ], loc="upper right")
    axR.legend(handles=[
        Line2D([0], [0], color="tab:green", label="Surviving resource"),
        Line2D([0], [0], color="lightgray", ls="--", label="Extinct"),
    ], loc="upper right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_eig_distribution(res, title="Eigenvalues real part distribution", bins=50, save_path=None):
    eig_init = np.concatenate([s["eig_init"] for s in res]).real
    eig_final = np.concatenate([s["history"][-1]["eigenvalues"] for s in res]).real

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(eig_init, bins=bins, density=True, alpha=0.5, label="Initialization", color="tab:blue")
    ax.hist(eig_final, bins=bins, density=True, alpha=0.5, label="After invasions", color="tab:red")
    ax.set_xlabel(r"$\text{Re}(\lambda)$")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path.rsplit(".", 1)[0] + ".pdf", format="pdf")
    plt.show()
    

def main():
    args = build_parser().parse_args()
    type_model = getattr(model, args.type_model)
    res = multiples_invasions(args.num_systems, args.num_species, args.num_resources, args.num_invasions, num_invaders, args.N_threshold, args.R_threshold, type_model)
    #plot_time_series(res[0], args.N_threshold, args.R_threshold, num_invaders)
    
    R_vect = np.array([inv["R_present"] for inv in res[0]["history"]])

    # mean general fitness
    mean_fitness_per_epoch = np.array([inv["gen_fit_mean"] for inv in res[0]["history"]])
    norm_mean = mean_fitness_per_epoch / R_vect
    n_epochs = len(norm_mean)
    epochs = np.arange(1, n_epochs + 1)
    plot_stat(norm_mean, epochs, r"$\bar{U} / |R|$", "General fitness mean")

    # standart deviation gebneral fitness
    std_fitness_per_epoch = np.array([inv["gen_fit_std"] for inv in res[0]["history"]])
    norm_std = std_fitness_per_epoch / R_vect
    plot_stat(norm_std, epochs, r"$\sigma_U / |R|$", "General fitness standart deviation")

    # probability invasion
    p_inv_vect = np.array([inv["invasion_proba"] for inv in res[0]["history"]])
    plot_stat(np.log10(p_inv_vect), epochs, r"$\text{log} p_{\text{inv}}$", "")

    # distribution 
    plot_eig_distribution(res)


if __name__ == "__main__":
    main()