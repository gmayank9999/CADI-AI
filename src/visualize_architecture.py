"""
Architecture Diagram Generator for CropGuard-YOLO
Generates a visual diagram showing the modified YOLOv8s architecture with CBAM, SE, and Transformer blocks.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import numpy as np

def create_architecture_diagram():
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Title
    ax.text(8, 11.5, 'CropGuard-YOLO Architecture', 
            fontsize=20, fontweight='bold', ha='center')
    ax.text(8, 11, 'Modified YOLOv8s with CBAM, SE-SPPF, and Transformer Fusion', 
            fontsize=12, ha='center', style='italic')
    
    # Color scheme
    color_input = '#E8F4F8'
    color_backbone = '#FFE6CC'
    color_cbam = '#FFB366'
    color_neck = '#D5E8D4'
    color_se = '#82B366'
    color_head = '#F8CECC'
    color_transformer = '#EA6B66'
    color_output = '#E1D5E7'
    
    y_base = 9.5
    
    # === INPUT ===
    input_box = FancyBboxPatch((0.5, y_base), 1.5, 0.6, 
                                boxstyle="round,pad=0.05", 
                                edgecolor='black', facecolor=color_input, linewidth=2)
    ax.add_patch(input_box)
    ax.text(1.25, y_base + 0.3, 'Input\n640×640', ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Arrow
    ax.arrow(2.1, y_base + 0.3, 0.3, 0, head_width=0.15, head_length=0.1, fc='black', ec='black')
    
    # === BACKBONE ===
    y_back = y_base - 0.5
    x_back = 2.5
    
    # Stem
    stem_box = FancyBboxPatch((x_back, y_back + 0.5), 1.2, 0.6, 
                               boxstyle="round,pad=0.05",
                               edgecolor='black', facecolor=color_backbone, linewidth=1.5)
    ax.add_patch(stem_box)
    ax.text(x_back + 0.6, y_back + 0.8, 'Conv\nStem', ha='center', va='center', fontsize=8)
    
    ax.arrow(x_back + 1.3, y_back + 0.8, 0.2, 0, head_width=0.1, head_length=0.08, fc='black', ec='black')
    
    # C2f layers with CBAM
    backbone_stages = [
        ('C2f-1\n64ch', False),
        ('C2f-2\n128ch', False),
        ('C2f-3\n256ch', True),   # P3 - has CBAM
        ('C2f-4\n512ch', True),   # P4 - has CBAM
        ('C2f-5\n512ch', True),   # P5 - has CBAM
    ]
    
    x_curr = x_back + 1.6
    for idx, (label, has_cbam) in enumerate(backbone_stages):
        # C2f block
        c2f_box = FancyBboxPatch((x_curr, y_back + 0.5), 0.8, 0.6,
                                  boxstyle="round,pad=0.05",
                                  edgecolor='black', facecolor=color_backbone, linewidth=1.5)
        ax.add_patch(c2f_box)
        ax.text(x_curr + 0.4, y_back + 0.8, label, ha='center', va='center', fontsize=7)
        
        if has_cbam:
            # CBAM block below
            cbam_box = FancyBboxPatch((x_curr, y_back - 0.2), 0.8, 0.5,
                                      boxstyle="round,pad=0.05",
                                      edgecolor='#FF6600', facecolor=color_cbam, 
                                      linewidth=2, linestyle='--')
            ax.add_patch(cbam_box)
            ax.text(x_curr + 0.4, y_back + 0.05, 'CBAM', ha='center', va='center', 
                   fontsize=7, fontweight='bold', color='#CC0000')
            
            # Vertical arrow C2f -> CBAM
            ax.arrow(x_curr + 0.4, y_back + 0.5, 0, -0.15, 
                    head_width=0.08, head_length=0.05, fc='red', ec='red', linewidth=1.5)
            # Vertical arrow CBAM -> next (upward for skip)
            ax.arrow(x_curr + 0.5, y_back - 0.2, 0, 0.65,
                    head_width=0.08, head_length=0.05, fc='red', ec='red', linewidth=1.5)
        
        # Horizontal arrow to next stage
        if idx < len(backbone_stages) - 1:
            ax.arrow(x_curr + 0.9, y_back + 0.8, 0.15, 0, 
                    head_width=0.1, head_length=0.08, fc='black', ec='black')
        
        x_curr += 1.1
    
    # === SPPF + SE ===
    x_sppf = x_curr + 0.2
    sppf_box = FancyBboxPatch((x_sppf, y_back + 0.5), 1, 0.6,
                              boxstyle="round,pad=0.05",
                              edgecolor='black', facecolor=color_neck, linewidth=1.5)
    ax.add_patch(sppf_box)
    ax.text(x_sppf + 0.5, y_back + 0.8, 'SPPF', ha='center', va='center', fontsize=8, fontweight='bold')
    
    # SE block below SPPF
    se_box = FancyBboxPatch((x_sppf, y_back - 0.2), 1, 0.5,
                            boxstyle="round,pad=0.05",
                            edgecolor='#00AA00', facecolor=color_se, 
                            linewidth=2, linestyle='--')
    ax.add_patch(se_box)
    ax.text(x_sppf + 0.5, y_back + 0.05, 'SE Block', ha='center', va='center', 
           fontsize=7, fontweight='bold', color='#006600')
    
    # Arrows SPPF <-> SE
    ax.arrow(x_sppf + 0.5, y_back + 0.5, 0, -0.15, 
            head_width=0.08, head_length=0.05, fc='green', ec='green', linewidth=1.5)
    ax.arrow(x_sppf + 0.6, y_back - 0.2, 0, 0.65,
            head_width=0.08, head_length=0.05, fc='green', ec='green', linewidth=1.5)
    
    ax.arrow(x_curr + 0.9, y_back + 0.8, 0.2, 0, 
            head_width=0.1, head_length=0.08, fc='black', ec='black')
    ax.arrow(x_sppf + 1.1, y_back + 0.8, 0.3, 0, 
            head_width=0.1, head_length=0.08, fc='black', ec='black')
    
    # === NECK (PANet) ===
    x_neck = x_sppf + 1.5
    y_neck = y_back + 0.5
    
    neck_box = FancyBboxPatch((x_neck, y_neck), 1.5, 0.6,
                              boxstyle="round,pad=0.05",
                              edgecolor='black', facecolor=color_neck, linewidth=1.5)
    ax.add_patch(neck_box)
    ax.text(x_neck + 0.75, y_neck + 0.3, 'PANet Neck\n(Upsample + Concat)', 
           ha='center', va='center', fontsize=8, fontweight='bold')
    
    # Arrow
    ax.arrow(x_neck + 1.6, y_neck + 0.3, 0.3, 0, 
            head_width=0.1, head_length=0.08, fc='black', ec='black')
    
    # === DETECTION HEAD ===
    x_head = x_neck + 2
    y_head_base = y_back + 2
    
    # Three detection scales (P3, P4, P5)
    scales = [
        ('P3/8\n80×80', 2),
        ('P4/16\n40×40', 0.8),
        ('P5/32\n20×20', -0.4)
    ]
    
    for idx, (scale_label, y_offset) in enumerate(scales):
        y_curr = y_head_base + y_offset
        
        # C2f block
        c2f_head = FancyBboxPatch((x_head, y_curr), 0.9, 0.5,
                                  boxstyle="round,pad=0.05",
                                  edgecolor='black', facecolor=color_head, linewidth=1.5)
        ax.add_patch(c2f_head)
        ax.text(x_head + 0.45, y_curr + 0.25, f'C2f\nHead', 
               ha='center', va='center', fontsize=7)
        
        # Transformer Fusion block
        trans_box = FancyBboxPatch((x_head + 1, y_curr), 1, 0.5,
                                   boxstyle="round,pad=0.05",
                                   edgecolor='#CC0000', facecolor=color_transformer, 
                                   linewidth=2, linestyle='--')
        ax.add_patch(trans_box)
        ax.text(x_head + 1.5, y_curr + 0.25, 'Transformer\nFusion', 
               ha='center', va='center', fontsize=7, fontweight='bold', color='#660000')
        
        # Detection head
        detect_box = FancyBboxPatch((x_head + 2.1, y_curr), 0.8, 0.5,
                                    boxstyle="round,pad=0.05",
                                    edgecolor='black', facecolor=color_output, linewidth=1.5)
        ax.add_patch(detect_box)
        ax.text(x_head + 2.5, y_curr + 0.25, f'Detect\n{scale_label}', 
               ha='center', va='center', fontsize=7, fontweight='bold')
        
        # Arrows
        ax.arrow(x_head + 0.95, y_curr + 0.25, 0.03, 0, 
                head_width=0.08, head_length=0.05, fc='red', ec='red', linewidth=1.5)
        ax.arrow(x_head + 2.05, y_curr + 0.25, 0.03, 0, 
                head_width=0.08, head_length=0.05, fc='black', ec='black')
    
    # Output
    y_output = y_head_base + 0.8
    output_box = FancyBboxPatch((x_head + 3, y_output - 0.3), 1.2, 1.2,
                                boxstyle="round,pad=0.05",
                                edgecolor='black', facecolor=color_output, linewidth=2)
    ax.add_patch(output_box)
    ax.text(x_head + 3.6, y_output + 0.3, 'Output\nBboxes', 
           ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Arrows from detection heads to output
    for idx, (_, y_offset) in enumerate(scales):
        y_curr = y_head_base + y_offset
        ax.plot([x_head + 2.9, x_head + 3], [y_curr + 0.25, y_output + 0.3], 
               'k-', linewidth=1.5)
    
    # === LEGEND ===
    legend_y = 0.8
    legend_items = [
        ('Standard YOLOv8 Component', color_backbone, 'solid'),
        ('+ CBAM Attention', color_cbam, 'dashed'),
        ('+ SE Block', color_se, 'dashed'),
        ('+ Transformer Fusion', color_transformer, 'dashed'),
    ]
    
    for idx, (label, color, style) in enumerate(legend_items):
        x_legend = 0.5 + idx * 3.8
        rect = FancyBboxPatch((x_legend, legend_y), 0.4, 0.3,
                              boxstyle="round,pad=0.02",
                              edgecolor='black', facecolor=color, 
                              linewidth=1.5, linestyle=style)
        ax.add_patch(rect)
        ax.text(x_legend + 0.6, legend_y + 0.15, label, 
               fontsize=8, va='center')
    
    # === MODULE DETAILS (Bottom) ===
    details_y = 0.1
    details_text = """
    CBAM: Channel Attention (AvgPool+MaxPool → MLP) + Spatial Attention (7×7 Conv)  |  
    SE: Global AvgPool → FC (reduce) → ReLU → FC (expand) → Sigmoid  |  
    Transformer: Multi-Head Self-Attention (4 heads) + FFN (GELU) + Residual
    """
    ax.text(8, details_y, details_text.strip(), 
           ha='center', va='center', fontsize=7, 
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    return fig

if __name__ == '__main__':
    fig = create_architecture_diagram()
    output_path = '../results/architecture_diagram.png'
    fig.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Architecture diagram saved to: {output_path}")
    plt.close()
