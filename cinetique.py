import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress

# --- 1. CHARGEMENT DES DONNÉES ---
data1 = pd.read_csv('data1.csv', sep=r'\s+')
data2 = pd.read_csv('data2.csv', sep=r'\s+')

def analyser_cinetique(df, nom_jeu):
    temps_k = [293, 303, 313, 323]
    t = df['time(s)'].values
    
    res_ordre1 = []
    res_ordre2 = []
    
    for T in temps_k:
        col = f'X_{T}K'
        X = df[col].values
        # Filtrage pour la zone de réaction significative
        mask = (X > 0.05) & (X < 0.95)
        t_fit, X_fit = t[mask], X[mask]
        
        # Régression Ordre 1
        reg1 = linregress(t_fit, -np.log(1 - X_fit))
        res_ordre1.append(reg1)
        
        # Régression Ordre 2
        reg2 = linregress(t_fit, X_fit / (1 - X_fit))
        res_ordre2.append(reg2)
        
    # Choix de l'ordre par le meilleur R² moyen
    m1 = np.mean([r.rvalue**2 for r in res_ordre1])
    m2 = np.mean([r.rvalue**2 for r in res_ordre2])
    
    if m1 > m2:
        ordre, final_res = 1, res_ordre1
    else:
        ordre, final_res = 2, res_ordre2
        
    ks = [r.slope for r in final_res]
    
    # Calcul des temps de demi-vie (t1/2)
    if ordre == 1:
        t_halfs = [np.log(2) / k for k in ks]
    else:
        t_halfs = [1.0 / k for k in ks]
    
    # --- AFFICHAGE DU TABLEAU DANS LE TERMINAL ---
    print(f"\n--- RÉSULTATS : {nom_jeu} (Ordre {ordre}) ---")
    print(f"{'Temp (K)':<10} | {'k (s⁻¹)':<12} | {'R²':<10} | {'t 1/2 (s)':<10}")
    print("-" * 52)
    for i, T in enumerate(temps_k):
        print(f"{T:<10} | {ks[i]:<12.4e} | {final_res[i].rvalue**2:<10.4f} | {t_halfs[i]:<10.2f}")

    # Arrhenius
    inv_T = 1.0 / np.array(temps_k)
    res_arr = linregress(inv_T, np.log(ks))
    Ea = -res_arr.slope * 8.314
    A = np.exp(res_arr.intercept)
    
    return {'ordre': ordre, 'temps': temps_k, 'ks': ks, 'Ea': Ea, 'A': A, 
            'inv_T': inv_T, 'ln_k': np.log(ks), 'res_arr': res_arr}

# --- 2. ANALYSE ---
res1 = analyser_cinetique(data1, "DATA 1")
res2 = analyser_cinetique(data2, "DATA 2")

print(f"\nSynthèse Énergétique :")
print(f"Data 1 -> Ea = {res1['Ea']/1000:.2f} kJ/mol")
print(f"Data 2 -> Ea = {res2['Ea']/1000:.2f} kJ/mol")

# --- 3. GRAPHIQUES ---
fig, axs = plt.subplots(1, 3, figsize=(18, 5))

def tracer(ax, df, res, titre):
    for i, T in enumerate(res['temps']):
        ax.scatter(df['time(s)'], df[f'X_{T}K'], label=f'{T}K', s=12, alpha=0.6)
        t_lin = np.linspace(0, df['time(s)'].max(), 200)
        k = res['ks'][i]
        # Courbe théorique
        if res['ordre'] == 1:
            x_lin = 1 - np.exp(-k * t_lin)
        else:
            x_lin = (k * t_lin) / (1 + k * t_lin)
        ax.plot(t_lin, x_lin, '--', lw=1.5, alpha=0.8)
    
    ax.set_title(f"{titre} (Ordre {res['ordre']})")
    ax.set_xlabel("Temps (s)")
    ax.set_ylabel("Avancement X")
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6)

tracer(axs[0], data1, res1, "Cinétique Data 1")
tracer(axs[1], data2, res2, "Cinétique Data 2")

# Graphe Arrhenius
axs[2].scatter(res1['inv_T'], res1['ln_k'], color='blue', label='Data 1')
axs[2].plot(res1['inv_T'], res1['res_arr'].slope*res1['inv_T'] + res1['res_arr'].intercept, 'b--')
axs[2].scatter(res2['inv_T'], res2['ln_k'], color='red', label='Data 2')
axs[2].plot(res2['inv_T'], res2['res_arr'].slope*res2['inv_T'] + res2['res_arr'].intercept, 'r--')
axs[2].set_title("Loi d'Arrhenius")
axs[2].set_xlabel("1/T (K⁻¹)")
axs[2].set_ylabel("ln(k)")
axs[2].legend()
axs[2].grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()