"""
PDF Report Generator
Generates comprehensive PDF reports for predictions
"""

from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
    PageBreak, KeepTogether
)
from reportlab.lib.colors import HexColor
from PIL import Image as PILImage
import io
from datetime import datetime
from typing import Dict
import numpy as np


def generate_pdf_report(
    prediction_result: Dict,
    original_image: PILImage.Image = None,
    attention_overlay: np.ndarray = None,
    output_path: str = None
) -> bytes:
    """
    Generate comprehensive PDF report
    
    Args:
        prediction_result: Prediction result dictionary
        original_image: Original input image
        attention_overlay: Attention overlay image
        output_path: Path to save PDF (optional)
        
    Returns:
        PDF bytes buffer
    """
    # Create buffer
    buffer = io.BytesIO()
    
    # Create document
    if output_path:
        doc = SimpleDocTemplate(output_path, pagesize=letter)
    else:
        doc = SimpleDocTemplate(buffer, pagesize=letter)
    
    # Container for the 'Flowable' objects
    elements = []
    
    # Styles
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=HexColor('#2E7D32'),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=HexColor('#1B5E20'),
        spaceAfter=12,
        fontName='Helvetica-Bold'
    )
    
    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['BodyText'],
        fontSize=11,
        alignment=TA_JUSTIFY,
        spaceAfter=12
    )
    
    # Title
    elements.append(Paragraph("🌱 KrishiDrishti AI", title_style))
    elements.append(Paragraph("Plant Disease Detection Report", styles['Heading2']))
    elements.append(Spacer(1, 0.2*inch))
    
    # Report info
    report_date = datetime.now().strftime("%B %d, %Y %I:%M %p")
    elements.append(Paragraph(f"<b>Report Generated:</b> {report_date}", body_style))
    elements.append(Spacer(1, 0.3*inch))
    
    # Detection Results Section
    elements.append(Paragraph("Detection Results", heading_style))
    elements.append(Spacer(1, 0.1*inch))
    
    # Results table
    disease_name = prediction_result['disease'].replace('___', ' - ').replace('_', ' ')
    confidence_pct = prediction_result['confidence'] * 100
    
    results_data = [
        ['Parameter', 'Value'],
        ['Detected Disease', disease_name],
        ['Confidence', f"{confidence_pct:.2f}%"],
        ['Severity Level', prediction_result['severity_level']],
        ['Severity Score', f"{prediction_result['severity_score']*100:.1f}%"],
        ['Inference Time', f"{prediction_result['inference_time']:.3f} seconds"]
    ]
    
    results_table = Table(results_data, colWidths=[2.5*inch, 3.5*inch])
    results_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#4CAF50')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('FONTNAME', (0, 1), (0, -1), 'Helvetica-Bold'),
    ]))
    
    elements.append(results_table)
    elements.append(Spacer(1, 0.3*inch))
    
    # Severity Description
    elements.append(Paragraph("Severity Assessment", heading_style))
    elements.append(Paragraph(prediction_result['severity_description'], body_style))
    elements.append(Spacer(1, 0.3*inch))
    
    # Images Section
    if original_image or attention_overlay is not None:
        elements.append(Paragraph("Visual Analysis", heading_style))
        elements.append(Spacer(1, 0.1*inch))
        
        images_data = []
        
        if original_image:
            # Save original image to buffer
            img_buffer = io.BytesIO()
            # Resize image
            display_image = original_image.copy()
            display_image.thumbnail((250, 250), PILImage.Resampling.LANCZOS)
            display_image.save(img_buffer, format='PNG')
            img_buffer.seek(0)
            
            img = Image(img_buffer, width=2.5*inch, height=2.5*inch)
            images_data.append(['Original Image', img])
        
        if attention_overlay is not None:
            # Save attention overlay to buffer
            overlay_buffer = io.BytesIO()
            if isinstance(attention_overlay, np.ndarray):
                overlay_image = PILImage.fromarray(attention_overlay)
            else:
                overlay_image = attention_overlay
            overlay_image.thumbnail((250, 250), PILImage.Resampling.LANCZOS)
            overlay_image.save(overlay_buffer, format='PNG')
            overlay_buffer.seek(0)
            
            overlay_img = Image(overlay_buffer, width=2.5*inch, height=2.5*inch)
            images_data.append(['Attention Heatmap', overlay_img])
        
        if images_data:
            # Transpose for side-by-side layout
            if len(images_data) == 2:
                img_table = Table(
                    [[images_data[0][1], images_data[1][1]],
                     [images_data[0][0], images_data[1][0]]],
                    colWidths=[3*inch, 3*inch]
                )
            else:
                img_table = Table(images_data, colWidths=[2*inch, 3*inch])
            
            img_table.setStyle(TableStyle([
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                ('FONTNAME', (0, 1), (-1, 1), 'Helvetica-Bold'),
            ]))
            
            elements.append(img_table)
            elements.append(Spacer(1, 0.3*inch))
    
    # Top Predictions
    elements.append(Paragraph("Top 5 Predictions", heading_style))
    elements.append(Spacer(1, 0.1*inch))
    
    pred_data = [['Rank', 'Disease', 'Confidence']]
    for i, pred in enumerate(prediction_result['top_predictions'][:5], 1):
        disease = pred['class'].replace('___', ' - ').replace('_', ' ')
        conf = f"{pred['confidence']*100:.2f}%"
        pred_data.append([str(i), disease, conf])
    
    pred_table = Table(pred_data, colWidths=[0.7*inch, 4*inch, 1.3*inch])
    pred_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), HexColor('#2196F3')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('ALIGN', (0, 0), (0, -1), 'CENTER'),
        ('ALIGN', (2, 0), (2, -1), 'RIGHT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 10),
        ('BACKGROUND', (0, 1), (-1, -1), colors.lightblue),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ]))
    
    elements.append(pred_table)
    elements.append(PageBreak())
    
    # Treatment Recommendations
    if 'treatment' in prediction_result:
        treatment = prediction_result['treatment']
        
        elements.append(Paragraph("Treatment Recommendations", heading_style))
        elements.append(Spacer(1, 0.2*inch))
        
        # Primary treatment
        elements.append(Paragraph("<b>Primary Treatment:</b>", body_style))
        elements.append(Paragraph(
            treatment['primary_treatment']['treatment'],
            body_style
        ))
        elements.append(Spacer(1, 0.1*inch))
        
        # Treatment details table
        treatment_details = [
            ['Application Method', treatment['primary_treatment']['application']],
            ['Frequency', treatment['primary_treatment']['frequency']],
            ['Duration', treatment['primary_treatment']['duration']],
            ['Estimated Cost', treatment['primary_treatment']['cost']]
        ]
        
        treatment_table = Table(treatment_details, colWidths=[2*inch, 4*inch])
        treatment_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ]))
        
        elements.append(treatment_table)
        elements.append(Spacer(1, 0.2*inch))
        
        # Precautions
        elements.append(Paragraph("<b>Precautions:</b>", body_style))
        for precaution in treatment['precautions']:
            elements.append(Paragraph(f"• {precaution}", body_style))
        elements.append(Spacer(1, 0.2*inch))
        
        # Alternative treatments
        if treatment['alternative_treatments']:
            elements.append(Paragraph("<b>Alternative Treatments:</b>", body_style))
            for alt in treatment['alternative_treatments']:
                elements.append(Paragraph(f"• {alt}", body_style))
            elements.append(Spacer(1, 0.2*inch))
        
        # Preventive measures
        elements.append(Paragraph("<b>Preventive Measures:</b>", body_style))
        for measure in treatment['preventive_measures'][:5]:
            elements.append(Paragraph(f"• {measure}", body_style))
    
    # Disclaimer
    elements.append(Spacer(1, 0.5*inch))
    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['BodyText'],
        fontSize=9,
        textColor=colors.grey,
        alignment=TA_JUSTIFY
    )
    
    elements.append(Paragraph(
        "<b>Disclaimer:</b> This report is generated by an AI system and should be used "
        "as a reference only. For critical decisions, please consult with agricultural "
        "experts or extension services. The accuracy of predictions depends on image "
        "quality and lighting conditions.",
        disclaimer_style
    ))
    
    # Footer
    elements.append(Spacer(1, 0.3*inch))
    footer_style = ParagraphStyle(
        'Footer',
        parent=styles['BodyText'],
        fontSize=9,
        textColor=colors.grey,
        alignment=TA_CENTER
    )
    
    elements.append(Paragraph(
        "KrishiDrishti AI - Powered by Vision Transformers<br/>"
        "For support, visit our website or contact technical support",
        footer_style
    ))
    
    # Build PDF
    doc.build(elements)
    
    # Return buffer
    if output_path:
        return None
    else:
        buffer.seek(0)
        return buffer.getvalue()


if __name__ == "__main__":
    # Test PDF generation
    print("PDF Report Generator Module")
    print("="*50)
    
    # Sample prediction result
    sample_result = {
        'success': True,
        'disease': 'Tomato___Early_blight',
        'confidence': 0.95,
        'severity_level': 'Moderate',
        'severity_score': 0.45,
        'severity_description': 'Infection has spread noticeably. Requires prompt treatment.',
        'top_predictions': [
            {'class': 'Tomato___Early_blight', 'confidence': 0.95},
            {'class': 'Tomato___Late_blight', 'confidence': 0.03},
            {'class': 'Tomato___Leaf_Mold', 'confidence': 0.01}
        ],
        'inference_time': 0.234,
        'treatment': {
            'primary_treatment': {
                'treatment': 'Apply copper fungicide',
                'application': 'Foliar spray',
                'frequency': 'Every 7-10 days',
                'duration': '3-4 weeks',
                'cost': '$25-40'
            },
            'precautions': [
                'Remove infected leaves',
                'Avoid overhead watering'
            ],
            'alternative_treatments': ['Mancozeb fungicide'],
            'preventive_measures': [
                'Maintain proper spacing',
                'Improve air circulation'
            ]
        }
    }
    
    # Generate PDF
    pdf_bytes = generate_pdf_report(sample_result)
    
    # Save test PDF
    with open('test_report.pdf', 'wb') as f:
        f.write(pdf_bytes)
    
    print("✓ Test PDF generated: test_report.pdf")
