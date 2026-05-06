import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def create_distribution_plot(data, column, title, color='#6366f1'):
    """Create a distribution plot for a column with dark theme."""
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#0A0F1C')
    ax.set_facecolor('#0A0F1C')
    
    sns.histplot(data[column], kde=True, color=color, ax=ax, edgecolor='white', alpha=0.8)
    
    ax.set_title(title, fontsize=14, fontweight='bold', color='white', pad=10)
    ax.set_xlabel(column.replace('_', ' ').title(), fontsize=12, color='#AAB2C8')
    ax.set_ylabel('Frequency', fontsize=12, color='#AAB2C8')
    
    ax.tick_params(colors='#AAB2C8')
    for spine in ax.spines.values():
        spine.set_color('#334155')
    
    plt.tight_layout()
    return fig

def create_correlation_heatmap(data, title='Feature Correlation'):
    """Create a correlation heatmap with dark theme."""
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor('#0A0F1C')
    ax.set_facecolor('#0A0F1C')
    
    corr_matrix = data.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    cmap = sns.dark_palette("#7B6FF8", as_cmap=True, reverse=True)
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                cmap=cmap, center=0, square=True, ax=ax,
                annot_kws={'color': 'white', 'size': 10})
    
    ax.set_title(title, fontsize=14, fontweight='bold', color='white', pad=10)
    
    ax.tick_params(colors='#AAB2C8')
    
    plt.tight_layout()
    return fig

def create_pie_chart(labels, sizes, title='Distribution'):
    """Create a pie chart for categorical distribution."""
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor('#0A0F1C')
    
    colors = ['#7B6FF8', '#E2366A']
    explode = (0.05, 0)
    ax.pie(sizes, explode=explode, labels=labels, colors=colors,
           autopct='%1.1f%%', shadow=True, startangle=90)
    ax.set_title(title, fontsize=14, fontweight='bold', color='white')
    
    return fig

def plot_confusion_matrix(cm, title='Confusion Matrix'):
    """Plot confusion matrix as heatmap with dark theme."""
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#0A0F1C')
    ax.set_facecolor('#0A0F1C')
    
    cmap = sns.light_palette("#7B6FF8", as_cmap=True)
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, 
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'], ax=ax,
                annot_kws={'size': 14, 'weight': 'bold'})
    
    ax.set_title(title, fontsize=14, fontweight='bold', color='white', pad=10)
    ax.set_xlabel('Predicted', fontsize=12, color='#AAB2C8')
    ax.set_ylabel('Actual', fontsize=12, color='#AAB2C8')
    
    ax.tick_params(colors='#AAB2C8')
    
    return fig