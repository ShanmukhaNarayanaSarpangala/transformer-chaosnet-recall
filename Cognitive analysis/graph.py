import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 11, 
    'axes.labelsize': 12, 
    'axes.titlesize': 14,
    'figure.titlesize': 16
})
ai_referential_scores = [40.85, 49.45, 29.24, 45.77, 25.44, 68.13, 49.13, 20.98, 43.03] 
ai_collaborative_scores = [40.96, 46.85, 46.29, 38.02, 29.23, 37.50, 49.32, 50.90, 18.99, 58.43]
control_scores = [76.32, 64.90, 72.77, 55.58, 82.74, 88.09, 96.58, 95.75, 93.57, 91.68]


plt.figure(figsize=(12, 6.5))

colors = {
    'referential': '#e74c3c',   
    'collaborative': '#f39c12', 
    'control': '#2ecc71'        
}
plt.plot(range(1, len(ai_referential_scores) + 1), ai_referential_scores, 
         marker='o', linestyle='-', linewidth=2.5, markersize=7,
         color=colors['referential'], label='AI-Referential (9 Participants)')

plt.plot(range(1, len(ai_collaborative_scores) + 1), ai_collaborative_scores, 
         marker='s', linestyle='-', linewidth=2.5, markersize=7,
         color=colors['collaborative'], label='AI-Collaborative (10 Participants)')

plt.plot(range(1, len(control_scores) + 1), control_scores, 
         marker='^', linestyle='-', linewidth=2.5, markersize=7,
         color=colors['control'], label='Control Group (10 Participants)')
plt.title("Phase 1 Behavioral Analysis: Knowledge Retention Trends Across Constraints", 
          fontsize=14, fontweight='bold', pad=15)
plt.xlabel("Participant Index (Within Group)", labelpad=10)
plt.ylabel("Cosine Similarity Score (%)", labelpad=10)
plt.xticks(range(1, max(len(ai_referential_scores), len(ai_collaborative_scores), len(control_scores)) + 1))
plt.ylim(0, 100)
plt.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='none')
plt.axhline(y=60, color='gray', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig("behavioral_retention_lines.png", dpi=300)
print("Line graph successfully plotted and saved as 'behavioral_retention_lines.png'!")
plt.show()