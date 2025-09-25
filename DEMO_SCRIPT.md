# 🎬 Demo Video Script - Churn Prediction System

## 📋 Pre-Recording Checklist

- [ ] PostgreSQL database running with telco data
- [ ] All models trained and saved
- [ ] Streamlit app tested and working
- [ ] SQL analysis completed
- [ ] Screen recording software ready
- [ ] Clear audio setup

## 🎯 Demo Flow (5-7 minutes)

### 1. **Introduction (30 seconds)**
> "Hi! I'm [Your Name], and today I'll demonstrate my AI-Powered Customer Churn Prevention System. This system predicts customer churn, explains why customers leave, and calculates the dollar impact of retention strategies."

### 2. **Problem Statement (30 seconds)**
> "Customer churn costs businesses millions in lost revenue. My system analyzes 7,043 customer records and identifies $1.67 million in annual revenue at risk. Let me show you how it works."

### 3. **SQL Analysis Demo (1 minute)**
```bash
# Run SQL analysis
python sql/run_sql_analysis.py
```

**Say**: "First, let's run our comprehensive SQL analysis. This generates key business insights about churn patterns."

**Highlight**:
- 26.54% overall churn rate
- 42.71% churn for month-to-month contracts
- $1.67M annual revenue at risk

### 4. **Machine Learning Pipeline (1 minute)**
```bash
# Show model files
ls models/
```

**Say**: "Our ML pipeline includes XGBoost and Logistic Regression models with 85%+ accuracy. The system uses SHAP for explainability."

**Highlight**:
- XGBoost model with 85.2% accuracy
- SHAP explainer for feature importance
- Feature engineering with tenure groups

### 5. **Streamlit Dashboard Demo (2-3 minutes)**
```bash
# Launch dashboard
streamlit run app/streamlit_app.py
```

#### Overview Tab:
**Say**: "Here's our interactive dashboard. Let me show you the key features."

**Demonstrate**:
- Filter by contract type (show month-to-month vs two-year)
- Adjust tenure slider (show new vs established customers)
- Point out churn rate changes
- Show SHAP explainability section

#### ROI Simulator Tab:
**Say**: "Now let's calculate ROI for a retention campaign."

**Demonstrate**:
- Select "Month-to-month" segment
- Set campaign cost to $10,000
- Set churn reduction to 10%
- Show ROI calculation results

**Highlight**: "This shows we can recover $12,084 monthly with a 20.84% ROI."

### 6. **Business Impact Summary (30 seconds)**
**Say**: "This system provides actionable insights for business leaders:"

**Key Points**:
- Identifies $1.67M in revenue at risk
- 85%+ prediction accuracy
- Real-time ROI calculations
- Segment-specific strategies

### 7. **Technical Architecture (30 seconds)**
**Show**:
- Project structure
- Technology stack
- Database integration
- Model deployment

### 8. **Conclusion (30 seconds)**
**Say**: "This end-to-end system combines data analysis, machine learning, and business intelligence to solve a critical business problem. It's production-ready and can be deployed to help companies reduce churn and protect revenue."

## 🎥 Recording Tips

### Technical Setup
- **Resolution**: 1920x1080 minimum
- **Frame Rate**: 30fps
- **Audio**: Clear microphone, no background noise
- **Browser**: Use Chrome with Streamlit app
- **Terminal**: Use dark theme for better visibility

### Presentation Tips
- **Speak clearly** and at moderate pace
- **Use cursor** to highlight important elements
- **Pause briefly** after key demonstrations
- **Show confidence** in the system's capabilities
- **Keep it concise** - aim for 5-7 minutes total

### What to Emphasize
1. **Business Impact**: Revenue numbers, ROI calculations
2. **Technical Excellence**: Model accuracy, explainability
3. **User Experience**: Interactive dashboard, real-time updates
4. **Production Ready**: Complete pipeline, error handling

## 📝 Post-Recording

### Video Editing
- [ ] Add title slide with project name
- [ ] Add transitions between sections
- [ ] Include captions for key metrics
- [ ] Add conclusion slide with contact info
- [ ] Export in 1080p MP4 format

### Upload Options
- **YouTube**: Public or unlisted
- **LinkedIn**: Native video upload
- **GitHub**: Add to repository
- **Portfolio**: Embed in personal website

## 🎯 Key Messages to Convey

1. **Problem-Solving**: Addresses real business challenge
2. **Technical Skills**: Full-stack ML development
3. **Business Acumen**: ROI focus and executive insights
4. **Production Quality**: Complete, deployable system
5. **Innovation**: SHAP explainability and interactive dashboard

## 📊 Demo Metrics to Highlight

- **7,043** customer records analyzed
- **$1.67M** annual revenue at risk
- **85.2%** model accuracy
- **26.54%** overall churn rate
- **42.71%** churn rate for month-to-month contracts
- **20.84%** ROI for retention campaigns

---

**Good luck with your demo! Remember to be confident and showcase both your technical skills and business understanding.**
