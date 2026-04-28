import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.random.seed(42)

#dataset
exam_scores = np.array([72, 85, 90, 68, 78, 95, 88, 74, 82, 79, 91, 65, 77, 83, 87, 70, 93, 76, 80, 84])

hours_studied = np.array([2, 4, 6, 3, 5, 8, 7, 2.5, 5.5, 4.5, 9, 1.5, 3.5, 6.5, 7.5, 2, 8.5, 3, 5, 6])

#part 1: variance using Var(X) = E(X^2) - [E(X)]^2
N = len(exam_scores)
EX = np.sum(exam_scores) / N
EX2 = np.sum(exam_scores**2) / N
EX_sq = EX**2
var_X = EX2 - EX_sq

print("PART 1: VARIANCE")
print(f"N : {N}")
print(f"E(X) : {EX:.4f}")
print(f"E(X^2) : {EX2:.4f}")
print(f"[E(X)]^2 : {EX_sq:.4f}")
print(f"Var(X) : {var_X:.4f}")

#part 2: standard deviation var(x) = sqrt(var(x))
sigma_X = np.sqrt(var_X)

print("\nPART 2: STANDARD DEVIATION")
print(f"SD(X) : {sigma_X:.4f}")
print(f"E(X) - SD : {EX - sigma_X:.2f}")
print(f"E(X) + SD : {EX + sigma_X:.2f}")
within_1sd = np.sum((exam_scores >= EX - sigma_X) & (exam_scores <= EX + sigma_X))
print(f"Within ±1SD : {within_1sd} / {N}")

#part 2 visualization
fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='#F7F9FC')
fig.suptitle("Exam Scores: Var(X) and SD(X)", fontsize=14, fontweight='bold')

ax1 = axes[0]
ax1.bar(range(len(np.sort(exam_scores))), np.sort(exam_scores), color='#4472C4', alpha=0.75, edgecolor='white')
ax1.axhline(EX, color='crimson', linewidth=2, linestyle='--', label=f'E(X) = {EX:.2f}')
ax1.set_xlabel('Student Index (sorted)')
ax1.set_ylabel('Score')
ax1.set_title('Exam Scores with E(X)')
ax1.legend()

ax2 = axes[1]
ax2.hist(exam_scores, bins=8, color='#70AD47', edgecolor='white', alpha=0.8)
ax2.axvline(EX, color='crimson', linewidth=2, linestyle='--', label=f'E(X) = {EX:.2f}')
ax2.axvline(EX - sigma_X, color='orange', linewidth=1.5, linestyle=':', label=f'±SD(X) = {sigma_X:.2f}')
ax2.axvline(EX + sigma_X, color='orange', linewidth=1.5, linestyle=':')
ax2.set_xlabel('Score')
ax2.set_ylabel('f(x)')
ax2.set_title(f'Distribution  (SD(X) = {sigma_X:.2f})')
ax2.legend()

plt.tight_layout()
plt.savefig('fig1_variance_stddev.png', dpi=150, bbox_inches='tight')
plt.close()

#part 3 correlation
#testing linear dependence between two random variables x hours and y scores
# p(X,Y) = Cov(X,Y) / SD(X)SD(Y)
rho, p_value = stats.pearsonr(hours_studied, exam_scores)

print("\nPART 3: CORRELATION")
print(f"p(X,Y) : {rho:.4f}")
print(f"p-value : {p_value:.6f}")
print(f"Conclusion : {'Dependent' if abs(rho) > 0.3 else 'Likely independent'}")

#scatter plot
fig, ax = plt.subplots(figsize=(8, 5), facecolor='#F7F9FC')
ax.scatter(hours_studied, exam_scores, color='#4472C4', s=70, edgecolors='white', zorder=3)
m, b = np.polyfit(hours_studied, exam_scores, 1)
x_line = np.linspace(hours_studied.min(), hours_studied.max(), 100)
ax.plot(x_line, m * x_line + b, color='crimson', linewidth=2, label=f'p(X,Y) = {rho:.3f}')
ax.set_xlabel('X - Hours Studied')
ax.set_ylabel('Y - Exam Score')
ax.set_title('p(X,Y): Linear Dependence between Hours Studied and Exam Score')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('fig2_correlation.png', dpi=150, bbox_inches='tight')
plt.close()

#part 3 dice simulation
#two independent random variables D1 and D2, each {1,2,3,4,5,6}
#independence: P(D1=a and D2=b) = P(D1=a) · P(D2=b)  for all a, b
n_rolls = 10000
die1 = np.random.randint(1, 7, n_rolls)
die2 = np.random.randint(1, 7, n_rolls)

p_d1_3 = np.mean(die1 == 3)
p_d2_4 = np.mean(die2 == 4)
p_joint = np.mean((die1 == 3) & (die2 == 4))
p_product = p_d1_3 * p_d2_4

print("\nPART 3: DICE SIMULATION")
print(f"P(D1=3) : {p_d1_3:.4f}  (theoretical: {1/6:.4f})")
print(f"P(D2=4) : {p_d2_4:.4f}  (theoretical: {1/6:.4f})")
print(f"P(D1=3 and D2=4) : {p_joint:.4f}  (theoretical: {1/36:.4f})")
print(f"P(D1=3) · P(D2=4) : {p_product:.4f}")
print(f"|Joint - Product| : {abs(p_joint - p_product):.6f}  → independent")

#dice plots
sums = die1 + die2
fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='#F7F9FC')
fig.suptitle("Dice Simulation (n = 10,000 rolls)", fontsize=14, fontweight='bold')

ax1 = axes[0]
unique, counts = np.unique(sums, return_counts=True)
empirical   = counts / n_rolls
theoretical = [(6 - abs(s - 7)) / 36 for s in unique]
ax1.bar(unique - 0.2, empirical,   0.35, label='Empirical',   color='#4472C4', alpha=0.8)
ax1.bar(unique + 0.2, theoretical, 0.35, label='Theoretical', color='#ED7D31', alpha=0.8)
ax1.set_xlabel('Sum of D1 + D2')
ax1.set_ylabel('P(Sum = s)')
ax1.set_title('Empirical vs. Theoretical')
ax1.set_xticks(unique)
ax1.legend()

ax2 = axes[1]
joint_obs = np.zeros((6, 6))
for i in range(1, 7):
    for j in range(1, 7):
        joint_obs[i-1, j-1] = np.mean((die1 == i) & (die2 == j))
im = ax2.imshow(joint_obs, cmap='Blues', aspect='auto')
ax2.set_xticks(range(6)); ax2.set_xticklabels(range(1, 7))
ax2.set_yticks(range(6)); ax2.set_yticklabels(range(1, 7))
ax2.set_xlabel('D2 value')
ax2.set_ylabel('D1 value')
ax2.set_title('Joint PMF  f(d1, d2) — Independence Check')
plt.colorbar(im, ax=ax2)

plt.tight_layout()
plt.savefig('fig3_dice_simulation.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nAll figures saved.")