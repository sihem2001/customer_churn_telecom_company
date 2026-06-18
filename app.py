import dash
from dash import dcc, html, Input, Output, State, callback
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import joblib
import os

# ── Load model & feature names ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:
    model         = joblib.load(os.path.join(BASE_DIR, "churn_xgb_pipeline.pkl"))
    feature_names = joblib.load(os.path.join(BASE_DIR, "churn_feature_names.pkl"))
    MODEL_LOADED  = True
except FileNotFoundError:
    MODEL_LOADED  = False
    feature_names = [
        "tenure", "MonthlyCharges", "TotalCharges",
        "SeniorCitizen", "Partner", "Dependents", "PaperlessBilling",
        "gender_Male",
        "MultipleLines_No phone service", "MultipleLines_Yes",
        "InternetService_Fiber optic", "InternetService_No",
        "OnlineSecurity_No internet service", "OnlineSecurity_Yes",
        "OnlineBackup_No internet service", "OnlineBackup_Yes",
        "DeviceProtection_No internet service", "DeviceProtection_Yes",
        "TechSupport_No internet service", "TechSupport_Yes",
        "StreamingTV_No internet service", "StreamingTV_Yes",
        "StreamingMovies_No internet service", "StreamingMovies_Yes",
        "Contract_One year", "Contract_Two year",
        "PaymentMethod_Credit card (automatic)",
        "PaymentMethod_Electronic check",
        "PaymentMethod_Mailed check",
    ]

# ── App setup ─────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
        external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css"
    ],
    suppress_callback_exceptions=True,
)
app.title = "Telecom Churn Predictor"
server = app.server

# ── Color palette ─────────────────────────────────────────────────────────────
COLORS = {
    "primary"   : "#D32F2F",  # Red
    "danger"    : "#EF4444",   # red  → churn
    "success"   : "#10B981",   # green → stay
    "warning"   : "#F59E0B",
    "bg"        : "#1A1A1A",   # Dark background
    "card"      : "#2D2D2D",   # Dark card background
    "text"      : "#FFFFFF",   # White text for dark mode
    "muted"     : "#B0B0B0",   # Light gray for muted text
    "border"    : "#404040",   # Dark border
    "pie_succ"  : "#005F02", 
    "pie_danger": "#D32F2F",
    "pie_mid"   : "#BCD9A2"
    
}

# ── Reusable card component ───────────────────────────────────────────────────
def metric_card(title, value, color=COLORS["primary"], icon="📊"):
    return dbc.Card([
        dbc.CardBody([
            html.Div(icon, style={"fontSize": "1.8rem", "marginBottom": "6px"}),
            html.P(title, style={"color": COLORS["muted"], "fontSize": "0.8rem",
                                  "margin": "0", "textTransform": "uppercase",
                                  "letterSpacing": "0.05em"}),
            html.H4(value, style={"color": color, "fontWeight": "700",
                                   "margin": "4px 0 0"}),
        ])
    ], style={"border": f"1px solid {COLORS['border']}", "borderRadius": "12px",
              "textAlign": "center", "background": COLORS["card"]})


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — Analytics Dashboard
# ══════════════════════════════════════════════════════════════════════════════
analytics_layout = dbc.Container([

    html.H2([    html.Span(
        html.I(className="fas fa-chart-pie", 
               style={"color": "white"}),
        style={
            "borderRadius": "50%",
            "marginRight": "10px",
        }
    ),
        "Analytics Overview"],  style={"fontWeight": "700", "textAlign": "center",
                                             "color": COLORS["text"],
                                             "marginBottom": "4px"}),
    html.P("Key insights about customer churn from the training dataset.",
           style={"color": COLORS["muted"], "marginBottom": "28px", "textAlign": "center"}),

    # KPI row
    dbc.Row([
        dbc.Col(metric_card("Total Customers",  "7,043", COLORS["primary"],  html.I(className="fas fa-users", style={"fontSize": "1.6rem", "color":"white"})), md=3),
        dbc.Col(metric_card("Churn Rate",        "26.5%", COLORS["danger"],   html.I(className="fas fa-exclamation-triangle", style={"fontSize": "1.6rem", "color":"white"})), md=3),
        dbc.Col(metric_card("Model AUC-ROC",     "~0.84", "#237227",  html.I(className="fas fa-robot", style={"fontSize": "1.6rem", "color":"white"})), md=3),
        dbc.Col(metric_card("Churn Recall",      "~80%",  COLORS["warning"],  html.I(className="fas fa-bullseye", style={"fontSize": "1.6rem", "color":"white"})), md=3),
    ], className="g-3 mb-4"),

    # Charts row 1
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Churn Distribution", style={"fontWeight": "600", "color": COLORS["text"]}),
                dbc.CardBody(dcc.Graph(id="churn-pie", config={"displayModeBar": False})),
            ], style={"borderRadius": "12px", "border": f"1px solid {COLORS['border']}", "background":COLORS["card"] }),
        ], md=4),

        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Churn by Contract Type", style={"fontWeight": "600", "color": COLORS["text"]}),
                dbc.CardBody(dcc.Graph(id="contract-bar", config={"displayModeBar": False})),
            ], style={"borderRadius": "12px", "border": f"1px solid {COLORS['border']}", "background":COLORS["card"]}),
        ], md=8),
    ], className="g-3 mb-4"),

    # Charts row 2
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Churn by Internet Service", style={"fontWeight": "600", "color": COLORS["text"]}),
                dbc.CardBody(dcc.Graph(id="internet-bar", config={"displayModeBar": False})),
            ], style={"borderRadius": "12px", "border": f"1px solid {COLORS['border']}", "background":COLORS["card"]}),
        ], md=6),

        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Monthly Charges: Churn vs Stay", style={"fontWeight": "600", "color": COLORS["text"]}),
                dbc.CardBody(dcc.Graph(id="charges-box", config={"displayModeBar": False})),
            ], style={"borderRadius": "12px", "border": f"1px solid {COLORS['border']}", "background":COLORS["card"]}),
        ], md=6),
    ], className="g-3"),

], fluid=True, style={"padding": "24px", "background": COLORS["bg"], "minHeight": "100vh"})


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — Live Prediction
# ══════════════════════════════════════════════════════════════════════════════
def form_label(text):
    return html.Label(text, style={"fontWeight": "600", "fontSize": "0.85rem",
                                    "color": COLORS["text"], "marginBottom": "4px"})

prediction_layout = dbc.Container([

    html.H2([
    html.I(className="fas fa-brain", 
           style={"color":"white", "marginRight": "12px"}),"Live Churn Prediction"], style={"fontWeight": "700","color": COLORS["text"],"marginBottom": "4px","textAlign": "center"}),
    html.P("Fill in the customer profile below and click Predict.",
           style={"color": COLORS["muted"], "marginBottom": "28px","textAlign": "center"}),

    dbc.Row([
        # ── LEFT: Form ──────────────────────────────────────────────────────
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("Customer Profile", className="mb-0",
                                       style={"fontWeight": "700" , "color": "white"})),
                dbc.CardBody([

                    # Section: Account Info
                    html.H6("Account Info", style={"color": COLORS["primary"],
                                                    "borderBottom": f"2px solid {COLORS['primary']}",
                                                    "paddingBottom": "6px", "marginBottom": "16px"}),
                    dbc.Row([
                        dbc.Col([
                            form_label("Tenure (months)"),
                            dbc.Input(id="inp-tenure", type="number", min=0, max=72,
                                      placeholder="e.g. 12", value=12,
                                      style={"borderRadius": "8px", "background": "#3D3D3D","color": "#FFFFFF", "border": f"1px solid {COLORS['border']}"}),
                        ], md=4),
                        dbc.Col([
                            form_label("Monthly Charges ($)"),
                            dbc.Input(id="inp-monthly", type="number", min=0, max=200,
                                      placeholder="e.g. 65.0", value=65.0,
                                      style={"borderRadius": "8px", "background": "#3D3D3D","color": "#FFFFFF", "border": f"1px solid {COLORS['border']}"}),
                        ], md=4),
                        dbc.Col([
                            form_label("Total Charges ($)"),
                            dbc.Input(id="inp-total", type="number", min=0,
                                      placeholder="e.g. 780.0", value=780.0,
                                      style={"borderRadius": "8px", "background": "#3D3D3D","color": "#FFFFFF", "border": f"1px solid {COLORS['border']}"}),
                        ], md=4),
                    ], className="mb-3"),

                    dbc.Row([
                        dbc.Col([
                            form_label("Gender"),
                            dcc.Dropdown(id="inp-gender",
                                options=[{"label": "Female", "value": 0},
                                         {"label": "Male",   "value": 1}],
                                value=0, clearable=False,
                                style={"borderRadius": "8px", "background": "#3D3D3D"}),
                        ], md=4),
                        dbc.Col([
                            form_label("Senior Citizen"),
                            dcc.Dropdown(id="inp-senior",
                                options=[{"label": "No",  "value": 0},
                                         {"label": "Yes", "value": 1}],
                                value=0, clearable=False,
                                 style={"borderRadius": "8px", "background": "#3D3D3D"}),
                        ], md=4),
                        dbc.Col([
                            form_label("Has Partner"),
                            dcc.Dropdown(id="inp-partner",
                                options=[{"label": "No",  "value": 0},
                                         {"label": "Yes", "value": 1}],
                                value=0, clearable=False,
                                 style={"borderRadius": "8px", "background": "#3D3D3D"}),
                        ], md=4),
                    ], className="mb-3"),

                    dbc.Row([
                        dbc.Col([
                            form_label("Has Dependents"),
                            dcc.Dropdown(id="inp-dependents",
                                options=[{"label": "No",  "value": 0},
                                         {"label": "Yes", "value": 1}],
                                value=0, clearable=False),
                        ], md=4),
                        dbc.Col([
                            form_label("Paperless Billing"),
                            dcc.Dropdown(id="inp-paperless",
                                options=[{"label": "No",  "value": 0},
                                         {"label": "Yes", "value": 1}],
                                value=1, clearable=False),
                        ], md=4),
                    ], className="mb-4"),

                    # Section: Services
                    html.H6("Services", style={"color": COLORS["primary"],
                                               "borderBottom": f"2px solid {COLORS['primary']}",
                                               "paddingBottom": "6px", "marginBottom": "16px"}),
                    dbc.Row([
                        dbc.Col([
                            form_label("Internet Service"),
                            dcc.Dropdown(id="inp-internet",
                                options=[
                                    {"label": "DSL",          "value": "DSL"},
                                    {"label": "Fiber optic",  "value": "Fiber optic"},
                                    {"label": "No",           "value": "No"},
                                ],
                                value="Fiber optic", clearable=False),
                        ], md=6),
                        dbc.Col([
                            form_label("Multiple Lines"),
                            dcc.Dropdown(id="inp-multilines",
                                options=[
                                    {"label": "No",                  "value": "No"},
                                    {"label": "Yes",                 "value": "Yes"},
                                    {"label": "No phone service",    "value": "No phone service"},
                                ],
                                value="No", clearable=False),
                        ], md=6),
                    ], className="mb-3"),

                    dbc.Row([
                        dbc.Col([
                            form_label("Online Security"),
                            dcc.Dropdown(id="inp-security",
                                options=[
                                    {"label": "No",                   "value": "No"},
                                    {"label": "Yes",                  "value": "Yes"},
                                    {"label": "No internet service",  "value": "No internet service"},
                                ],
                                value="No", clearable=False),
                        ], md=6),
                        dbc.Col([
                            form_label("Online Backup"),
                            dcc.Dropdown(id="inp-backup",
                                options=[
                                    {"label": "No",                   "value": "No"},
                                    {"label": "Yes",                  "value": "Yes"},
                                    {"label": "No internet service",  "value": "No internet service"},
                                ],
                                value="No", clearable=False),
                        ], md=6),
                    ], className="mb-3"),

                    dbc.Row([
                        dbc.Col([
                            form_label("Device Protection"),
                            dcc.Dropdown(id="inp-device",
                                options=[
                                    {"label": "No",                   "value": "No"},
                                    {"label": "Yes",                  "value": "Yes"},
                                    {"label": "No internet service",  "value": "No internet service"},
                                ],
                                value="No", clearable=False),
                        ], md=6),
                        dbc.Col([
                            form_label("Tech Support"),
                            dcc.Dropdown(id="inp-tech",
                                options=[
                                    {"label": "No",                   "value": "No"},
                                    {"label": "Yes",                  "value": "Yes"},
                                    {"label": "No internet service",  "value": "No internet service"},
                                ],
                                value="No", clearable=False),
                        ], md=6),
                    ], className="mb-3"),

                    dbc.Row([
                        dbc.Col([
                            form_label("Streaming TV"),
                            dcc.Dropdown(id="inp-tv",
                                options=[
                                    {"label": "No",                   "value": "No"},
                                    {"label": "Yes",                  "value": "Yes"},
                                    {"label": "No internet service",  "value": "No internet service"},
                                ],
                                value="No", clearable=False),
                        ], md=6),
                        dbc.Col([
                            form_label("Streaming Movies"),
                            dcc.Dropdown(id="inp-movies",
                                options=[
                                    {"label": "No",                   "value": "No"},
                                    {"label": "Yes",                  "value": "Yes"},
                                    {"label": "No internet service",  "value": "No internet service"},
                                ],
                                value="No", clearable=False),
                        ], md=6),
                    ], className="mb-4"),

                    # Section: Contract & Payment
                    html.H6("Contract & Payment", style={"color": COLORS["primary"],
                                                          "borderBottom": f"2px solid {COLORS['primary']}",
                                                          "paddingBottom": "6px", "marginBottom": "16px"}),
                    dbc.Row([
                        dbc.Col([
                            form_label("Contract Type"),
                            dcc.Dropdown(id="inp-contract",
                                options=[
                                    {"label": "Month-to-month", "value": "Month-to-month"},
                                    {"label": "One year",       "value": "One year"},
                                    {"label": "Two year",       "value": "Two year"},
                                ],
                                value="Month-to-month", clearable=False),
                        ], md=6),
                        dbc.Col([
                            form_label("Payment Method"),
                            dcc.Dropdown(id="inp-payment",
                                options=[
                                    {"label": "Electronic check",          "value": "Electronic check"},
                                    {"label": "Mailed check",              "value": "Mailed check"},
                                    {"label": "Bank transfer (automatic)", "value": "Bank transfer (automatic)"},
                                    {"label": "Credit card (automatic)",   "value": "Credit card (automatic)"},
                                ],
                                value="Electronic check", clearable=False),
                        ], md=6),
                    ], className="mb-4"),

                    # Submit
                    dbc.Button("Predict Churn", id="btn-predict", n_clicks=0,
                               color="primary", size="lg",
                               style={"width": "100%", "borderRadius": "10px",
                                      "fontWeight": "500", "fontSize": "1rem",
                                      "background": COLORS["primary"],
                                      "border": "none"}),
                ]),
            ], style={"borderRadius": "14px", "border": f"1px solid {COLORS['border']}",
                      "boxShadow": "0 2px 12px rgba(0,0,0,0.06)" ,  "background": "#000000" }),
        ], md=8),


        # ── RIGHT: Result ────────────────────────────────────────────────────
        dbc.Col([
            html.Div(id="prediction-result"),
        ], md=4),
    ], className="g-4"),

], fluid=True, style={"padding": "24px", "background": COLORS["bg"], "minHeight": "100vh"})




# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — Home (Storytelling)
# ══════════════════════════════════════════════════════════════════════════════
home_layout = dbc.Container([
    
    # Hero Section
    dbc.Row([
        dbc.Col([
            html.H1(" Welcome to Telecom Churn Predictor", 
                    style={"fontWeight": "600", "fontSize": "2.5rem", 
                           "color": COLORS["text"], "marginBottom": "10px" , "textAlign": "center" }),
            html.P("Understanding customer churn through data-driven insights", 
                   style={"fontSize": "1.2rem", "color": COLORS["muted"], 
                          "marginBottom": "30px" , "textAlign": "center" }),
            html.Hr(),
        ], width=12)
    ], className="mb-4"),
    
    # Storytelling Cards
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div( html.I(className="fas fa-user-slash", 
           style={"fontSize": "2.5rem", "color": COLORS["primary"]}), style={"fontSize": "2.5rem"}),
                    html.H4("What is Customer Churn?", 
                            style={"fontWeight": "400", "marginTop": "10px" , "color":"white" , "textAlign": "center"}),
                    html.P("Customer churn occurs when customers stop doing business with a company. "
                          "In telecom, this means customers cancel their subscriptions or switch providers.",
                          style={"color": COLORS["muted"], "textAlign": "center"}),
                ] , style={"background": COLORS["card"]  })
            ], style={"background": COLORS["card"],"boxShadow": "0 4px 12px rgba(211, 47, 47, 0.4)", "borderRadius": "12px", "border": f"1px solid {COLORS['border']}",
                      "height": "100%", "padding": "10px"})
        ], md=4),
        
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div( html.I(className="fas fa-chart-line", 
           style={"fontSize": "2.5rem", "color": COLORS["primary"]}), style={"fontSize": "2.5rem"}),
                    html.H4("Why Predict Churn?", 
                            style={"fontWeight": "400", "marginTop": "10px", "color":"white" , "textAlign": "center"}),
                    html.P("Predicting churn helps businesses:",
                          style={"color": COLORS["muted"], "textAlign": "center"}),
                    html.Ul([
                        html.Li("Identify at-risk customers early"),
                        html.Li("Take proactive retention actions"),
                        html.Li("Reduce customer acquisition costs"),
                        html.Li("Improve customer satisfaction"),
                    ], style={"color": COLORS["muted"], "paddingLeft": "20px"})
                ] , style={"background": COLORS["card"]})
            ], style={"background": COLORS["card"], "boxShadow": "0 4px 12px rgba(211, 47, 47, 0.4)", "borderRadius": "12px", "border": f"1px solid {COLORS['border']}",
                      "height": "100%", "padding": "10px"})
        ], md=4),
        
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div( html.I(className="fas fa-cogs", 
           style={"fontSize": "2.5rem", "color": COLORS["primary"]}), style={"fontSize": "2.5rem"}),
                    html.H4("How It Works", 
                            style={"fontWeight": "400", "marginTop": "10px", "color":"white", "textAlign": "center"}),
                    html.P("Our ML model analyzes customer data and predicts churn probability:",
                          style={"color": COLORS["muted"], "textAlign": "center"}),
                    html.Ol([
                        html.Li("Enter customer details"),
                        html.Li("Model processes the data"),
                        html.Li("Get churn probability score"),
                        html.Li("Take action if high risk"),
                    ], style={"color": COLORS["muted"], "paddingLeft": "20px"})
                ])
            ], style={"background": COLORS["card"], "boxShadow": "0 4px 12px rgba(211, 47, 47, 0.4)", "borderRadius": "12px", "border": f"1px solid {COLORS['border']}",
                      "height": "100%", "padding": "10px" })
        ], md=4),
    ], className="mb-4"),
    
    # Key Statistics Section
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(    [
        html.I(
            className="fas fa-signal",
            style={
                "marginRight": "10px",
                "color": COLORS["muted"]
            }
        ),
        html.Span("Key Statistics", style={"fontWeight": "700", "color":COLORS["muted"]})
    ]),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            html.H3("26.5%", 
                                    style={"color": COLORS["danger"], 
                                           "fontWeight": "600", "textAlign": "center"}),
                            html.P("Average Churn Rate", 
                                   style={"color": COLORS["muted"], "textAlign": "center"}),
                        ], md=3),
                        dbc.Col([
                            html.H3("7,043", 
                                    style={"color": COLORS["danger"], 
                                           "fontWeight": "600", "textAlign": "center"}),
                            html.P("Total Customers", 
                                   style={"color": COLORS["muted"], "textAlign": "center"}),
                        ], md=3),
                        dbc.Col([
                            html.H3("~84%", 
                                    style={"color": COLORS["success"], 
                                           "fontWeight": "600", "textAlign": "center"}),
                            html.P("Model Accuracy (AUC-ROC)", 
                                   style={"color": COLORS["muted"], "textAlign": "center"}),
                        ], md=3),
                        dbc.Col([
                            html.H3("Fiber Optic", 
                                    style={"color": COLORS["warning"], 
                                           "fontWeight": "600", "textAlign": "center"}),
                            html.P("Highest Churn Service", 
                                   style={"color": COLORS["muted"], "textAlign": "center"}),
                        ], md=3),
                    ])
                ])
            ], style={"borderRadius": "12px",
                      "border": f"1px solid {COLORS['border']}",
                     "backgroundColor": COLORS["card"]
                     }
                    )
        ], width=12)
    ], className="mb-4"),
    
    # Call to Action
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H4(html.I(className="fas fa-brain",style={"fontSize": "2.5rem", "color": COLORS["primary"]}), 
                            style={"fontWeight": "700", "textAlign": "center"}),
                    html.P("Use our ML model to predict customer churn in real-time.",
                          style={"textAlign": "center", "color": COLORS["muted"]}),
                    html.Div([
                        dbc.Button("Go to Predictor", href="/predict", 
                                   color="primary", size="lg",
                                   style={"background": COLORS["primary"], "boxShadow": "0 4px 12px rgba(211, 47, 47, 0.4)",
                                          "border": "none"}),
                    ], style={"textAlign": "center"})
                ])
            ], style={"borderRadius": "12px", "border": f"1px solid {COLORS['border']}",
                      "background": COLORS["card"]})
        ], width=12)
    ])
    
], fluid=True, style={"padding": "24px", "background": COLORS["bg"], "minHeight": "100vh"})
# ══════════════════════════════════════════════════════════════════════════════
#  NAV + ROOT LAYOUT
# ══════════════════════════════════════════════════════════════════════════════
navbar = dbc.Navbar(
    dbc.Container([
        dbc.NavbarBrand(" Telecom Churn Predictor", href="/",
                        style={"fontWeight": "800", "fontSize": "1.15rem",
                               "color": "white"}),
        dbc.Nav([
            # Home link
            dbc.NavItem(dbc.NavLink("Home", href="/", active="exact",
                                    style={"color": "white", "fontWeight": "400"})),
            # Analytics link - ADD THIS BACK
            dbc.NavItem(dbc.NavLink("Analytics", href="/analytics", active="exact",
                                    style={"color": "white", "fontWeight": "400"})),
            # Predict link
            dbc.NavItem(dbc.NavLink("Predict", href="/predict", active="exact",
                                    style={"color": "white", "fontWeight": "400"})),
        ], navbar=True),
    ]),
    color="#D32F2F",
    dark=True,
    style={"boxShadow": "0 4px 12px rgba(255, 0, 0, 0.4)"},
)

app.layout = html.Div([
    dcc.Location(id="url", refresh=False),
    navbar,
    html.Div(id="page-content"),
])


# ══════════════════════════════════════════════════════════════════════════════
#  CALLBACKS
# ══════════════════════════════════════════════════════════════════════════════

# ── Routing ──────────────────────────────────────────────────────────────────
@callback(Output("page-content", "children"), Input("url", "pathname"))
def display_page(pathname):
    if pathname == "/":
        return home_layout           # Home page at /
    elif pathname == "/analytics":   # ADD THIS BACK
        return analytics_layout      # Analytics page at /analytics
    elif pathname == "/predict":
        return prediction_layout     # Prediction page at /predict
    else:
        return home_layout           # Default to home if URL not found

# ── Analytics charts (static from known dataset stats) ───────────────────────
@callback(
    Output("churn-pie",    "figure"),
    Output("contract-bar", "figure"),
    Output("internet-bar", "figure"),
    Output("charges-box",  "figure"),
    Input("url", "pathname"),
)
def update_analytics(_):
    import plotly.graph_objects as go
    import plotly.express as px

    PLOT_BG   = "rgba(0,0,0,0)"
    FONT_CLR  = COLORS["text"]
    layout_base = dict(paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
                       font_color=FONT_CLR, margin=dict(l=10, r=10, t=10, b=10))

    # Pie
    pie = go.Figure(go.Pie(
        labels=["Stay", "Churn"],
        values=[5174, 1869],
        hole=0.55,
        marker_colors=[COLORS["pie_succ"], COLORS["pie_danger"]],
        textinfo="percent+label",
    ))
    pie.update_layout(**layout_base, showlegend=False, height=260)

    # Contract bar
    contract_data = {
        "Contract":  ["Month-to-month", "One year", "Two year"],
        "Churn %":   [42.7, 11.3, 2.8],
    }
    bar1 = px.bar(contract_data, x="Contract", y="Churn %",
                  color="Churn %",
                  color_continuous_scale=[COLORS["pie_mid"], COLORS["pie_succ"], COLORS["pie_danger"]])
    bar1.update_layout(**layout_base, coloraxis_showscale=False, height=260)
    bar1.update_traces(marker_line_width=0)

    # Internet bar
    internet_data = {
        "Service":  ["DSL", "Fiber optic", "No internet"],
        "Churn %":  [19.0, 41.9, 7.4],
    }
    bar2 = px.bar(internet_data, x="Service", y="Churn %",
                  color="Churn %",
                  color_continuous_scale=[COLORS["pie_mid"], COLORS["pie_succ"], COLORS["pie_danger"]])
    bar2.update_layout(**layout_base, coloraxis_showscale=False, height=260)
    bar2.update_traces(marker_line_width=0)

    # Box
    np.random.seed(42)
    stay_charges  = np.random.normal(61, 18, 5174).clip(18, 120)
    churn_charges = np.random.normal(74, 22, 1869).clip(18, 120)
    box = go.Figure([
        go.Box(y=stay_charges,  name="Stay",  marker_color=COLORS["success"],
               boxmean=True),
        go.Box(y=churn_charges, name="Churn", marker_color=COLORS["danger"],
               boxmean=True),
    ])
    box.update_layout(**layout_base, height=260, yaxis_title="Monthly Charges ($)")

    return pie, bar1, bar2, box


# ── Prediction ────────────────────────────────────────────────────────────────
@callback(
    Output("prediction-result", "children"),
    Input("btn-predict", "n_clicks"),
    State("inp-tenure",     "value"),
    State("inp-monthly",    "value"),
    State("inp-total",      "value"),
    State("inp-gender",     "value"),
    State("inp-senior",     "value"),
    State("inp-partner",    "value"),
    State("inp-dependents", "value"),
    State("inp-paperless",  "value"),
    State("inp-internet",   "value"),
    State("inp-multilines", "value"),
    State("inp-security",   "value"),
    State("inp-backup",     "value"),
    State("inp-device",     "value"),
    State("inp-tech",       "value"),
    State("inp-tv",         "value"),
    State("inp-movies",     "value"),
    State("inp-contract",   "value"),
    State("inp-payment",    "value"),
    prevent_initial_call=True,
)
def predict(n_clicks, tenure, monthly, total, gender, senior, partner,
            dependents, paperless, internet, multilines, security,
            backup, device, tech, tv, movies, contract, payment):

    if not MODEL_LOADED:
        return dbc.Alert(
            [html.Strong("⚠️ Model not loaded. "),
             "Place churn_xgb_pipeline.pkl and churn_feature_names.pkl "
             "in the same folder as app.py, then restart."],
            color="warning", style={"borderRadius": "12px"},
        )

    # Build zero-filled input row
    row = {col: 0 for col in feature_names}

    # Numeric
    row["tenure"]         = float(tenure  or 0)
    row["MonthlyCharges"] = float(monthly or 0)
    row["TotalCharges"]   = float(total   or 0)

    # Binary flags
    row["SeniorCitizen"]   = int(senior     or 0)
    row["Partner"]         = int(partner    or 0)
    row["Dependents"]      = int(dependents or 0)
    row["PaperlessBilling"]= int(paperless  or 0)

    # Gender (one-hot: gender_Male)
    if "gender_Male" in row:
        row["gender_Male"] = int(gender == 1)

    # Internet service one-hot
    if internet == "Fiber optic" and "InternetService_Fiber optic" in row:
        row["InternetService_Fiber optic"] = 1
    elif internet == "No" and "InternetService_No" in row:
        row["InternetService_No"] = 1
    # DSL → both columns = 0 (base category)

    # Multiple lines one-hot
    if multilines == "Yes" and "MultipleLines_Yes" in row:
        row["MultipleLines_Yes"] = 1
    elif multilines == "No phone service" and "MultipleLines_No phone service" in row:
        row["MultipleLines_No phone service"] = 1

    # Helper for boolean services
    def set_service(col_yes, col_noint, value):
        if value == "Yes"                and col_yes   in row: row[col_yes]   = 1
        if value == "No internet service" and col_noint in row: row[col_noint] = 1

    set_service("OnlineSecurity_Yes",     "OnlineSecurity_No internet service",     security)
    set_service("OnlineBackup_Yes",       "OnlineBackup_No internet service",       backup)
    set_service("DeviceProtection_Yes",   "DeviceProtection_No internet service",   device)
    set_service("TechSupport_Yes",        "TechSupport_No internet service",        tech)
    set_service("StreamingTV_Yes",        "StreamingTV_No internet service",        tv)
    set_service("StreamingMovies_Yes",    "StreamingMovies_No internet service",    movies)

    # Contract one-hot
    if contract == "One year"  and "Contract_One year"  in row: row["Contract_One year"]  = 1
    if contract == "Two year"  and "Contract_Two year"  in row: row["Contract_Two year"]  = 1

    # Payment one-hot
    if payment == "Credit card (automatic)"   and "PaymentMethod_Credit card (automatic)"   in row:
        row["PaymentMethod_Credit card (automatic)"]   = 1
    if payment == "Electronic check"          and "PaymentMethod_Electronic check"          in row:
        row["PaymentMethod_Electronic check"]          = 1
    if payment == "Mailed check"              and "PaymentMethod_Mailed check"              in row:
        row["PaymentMethod_Mailed check"]              = 1

    # Build DataFrame and predict
    X_new = pd.DataFrame([row])[feature_names]
    prob  = model.predict_proba(X_new)[0, 1]
    flag  = int(prob >= 0.55)

    pct   = prob * 100
    color = COLORS["danger"] if flag else COLORS["success"]
    # icon  = "⚠️ CHURN RISK" if flag else "✅ LIKELY TO STAY"
    icon = html.Div([
    html.I(
        className="fas fa-exclamation-triangle" if flag else "fas fa-check-circle",
        style={"color": "white", "marginRight": "8px"}
    ),
    html.Span(
        "CHURN RISK" if flag else "LIKELY TO STAY",
        style={"color": "white", "textAlign": "center"}
    )
], style={"display": "flex", "alignItems": "center"})
    msg   = ("This customer is at high risk of churning. Consider a retention offer."
             if flag else
             "This customer is likely to stay. Keep up the good service!")

    # Gauge bar width
    bar_pct = f"{pct:.0f}%"

    return dbc.Card([
        dbc.CardBody([
            html.H5("Prediction Result", style={"fontWeight": "700", "marginBottom": "20px", "color": "white", "textAlign": "center",}),

            # Big verdict
            html.Div(icon, style={
                "background": color, "color": "white",
                "borderRadius": "10px", "padding": "14px 10px",
                "textAlign": "center", "fontWeight": "800",
                "fontSize": "1.1rem", "marginBottom": "20px",
                "letterSpacing": "0.04em", 
            }),

            # Probability display
            html.P("Churn Probability", style={"fontWeight": "600", "marginBottom": "6px",
                                                "fontSize": "0.85rem", "color": COLORS["muted"]}),
            html.H2(f"{pct:.1f}%", style={"color": color, "fontWeight": "800",
                                             "marginBottom": "10px"}),

            # Gauge bar
            html.Div([
                html.Div(style={
                    "height": "12px", "borderRadius": "6px",
                    "background": "#E2E8F0", "overflow": "hidden", "marginBottom": "20px",
                }),
                html.Div(style={
                    "height": "12px", "borderRadius": "6px",
                    "background": color, "width": bar_pct,
                    "marginTop": "-32px", "transition": "width 0.6s ease",
                }),
            ]),

            html.Hr(),
            html.P(msg, style={"color": COLORS["muted"], "fontSize": "0.9rem",
                                "marginBottom": "20px"}),

            # Risk factor chips
            html.P("Key Risk Factors", style={"fontWeight": "600", "fontSize": "0.85rem",
                                               "marginBottom": "8px",  "color": "white"}),
            html.Div([
                dbc.Badge("Month-to-month contract" if contract == "Month-to-month" else f"{contract} contract",
                          color="danger" if contract == "Month-to-month" else "success",
                          className="me-1 mb-1"),
                dbc.Badge(f"Tenure: {tenure}mo",
                          color="danger" if (tenure or 0) < 12 else "success",
                          className="me-1 mb-1"),
                dbc.Badge(f"${monthly}/mo",
                          color="danger" if (monthly or 0) > 70 else "success",
                          className="me-1 mb-1"),
                dbc.Badge("Fiber optic" if internet == "Fiber optic" else internet,
                          color="warning" if internet == "Fiber optic" else "secondary",
                          className="me-1 mb-1"),
            ]),
        ])
    ], style={
        "borderRadius": "14px",
        "border": f"2px solid {color}",
        "boxShadow": f"0 4px 20px {color}33", "background" : COLORS["card"]
    })


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=7860)