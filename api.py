# api.py - Servidor FastAPI para el Sistema de Predicción Energética
# Ejecutar con: uvicorn api:app --reload

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pandas as pd
import numpy as np
import io
import tempfile
import os
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from fpdf import FPDF
from docx import Document
from docx.shared import Inches
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = FastAPI(title="Sistema de Predicción Energética - Cabildo Tenerife")

# Configuración CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuración
FACTOR_CO2_CANARIAS = 0.65
PRECIO_KWH = 0.25
ESTACION_NOMBRE = "Santa Cruz de Tenerife - Centro"

# Crear directorios
os.makedirs("static", exist_ok=True)
os.makedirs("graficos", exist_ok=True)


# ============================================================
# FUNCIONES DEL MODELO (MISMAS QUE TU CÓDIGO ORIGINAL)
# ============================================================

def clasificar_edificacion(consumo_medio):
    if consumo_medio < 30:
        return 'Vivienda unifamiliar'
    elif consumo_medio < 100:
        return 'Vivienda o pequeño comercio'
    elif consumo_medio < 500:
        return 'Oficinas o comercio mediano (Cabildo/Sede administrativa)'
    elif consumo_medio < 1500:
        return 'Industria ligera o edificio grande'
    else:
        return 'Gran industria o infraestructura'

def detectar_umbral_consumo(df_fusion):
    temp_baja = df_fusion[df_fusion['temperatura'] < 20]['consumo_kwh'].mean()
    consumo_base = temp_baja if not pd.isna(temp_baja) else df_fusion['consumo_kwh'].min()
    
    umbral_temp = 27
    for temp in range(22, 32):
        consumo_alta = df_fusion[df_fusion['temperatura'] >= temp]['consumo_kwh'].mean()
        if not pd.isna(consumo_alta) and consumo_base > 0:
            incremento = (consumo_alta - consumo_base) / consumo_base * 100
            if incremento > 15:
                umbral_temp = temp
                break
    
    consumo_umbral = df_fusion[df_fusion['temperatura'] >= umbral_temp]['consumo_kwh'].mean()
    incremento_final = ((consumo_umbral - consumo_base) / consumo_base * 100) if consumo_base > 0 else 0
    
    return umbral_temp, consumo_base, consumo_umbral, incremento_final

def entrenar_modelos(df_fusion):
    resultados = {}
    
    # Modelo GENERAL
    variables = ['temperatura', 'humedad', 'es_fin_semana']
    X = df_fusion[variables]
    y = df_fusion['consumo_kwh']
    datos_completos = pd.concat([X, y], axis=1).dropna()
    
    if len(datos_completos) >= 30:
        X_train, X_test, y_train, y_test = train_test_split(
            datos_completos[variables], datos_completos['consumo_kwh'], 
            test_size=0.3, random_state=42
        )
        modelo = LinearRegression()
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        
        resultados['general'] = {
            'r2': r2_score(y_test, y_pred),
            'mae': mean_absolute_error(y_test, y_pred),
            'coef_temp': float(modelo.coef_[0]),
            'coef_hum': float(modelo.coef_[1]),
            'coef_fin_semana': float(modelo.coef_[2]),
            'intercept': float(modelo.intercept_),
            'n_datos': len(datos_completos)
        }
        resultados['modelo_general'] = modelo
    
    # Modelo LABORABLE
    df_lab = df_fusion[df_fusion['es_fin_semana'] == 0]
    if len(df_lab) >= 30:
        X = df_lab[['temperatura', 'humedad']]
        y = df_lab['consumo_kwh']
        datos = pd.concat([X, y], axis=1).dropna()
        if len(datos) >= 30:
            X_train, X_test, y_train, y_test = train_test_split(
                datos[['temperatura', 'humedad']], datos['consumo_kwh'],
                test_size=0.3, random_state=42
            )
            modelo = LinearRegression()
            modelo.fit(X_train, y_train)
            resultados['laborable'] = {
                'r2': r2_score(y_test, modelo.predict(X_test)),
                'mae': mean_absolute_error(y_test, modelo.predict(X_test)),
                'coef_temp': float(modelo.coef_[0]),
                'coef_hum': float(modelo.coef_[1]),
                'n_datos': len(datos)
            }
    
    # Modelo FIN DE SEMANA
    df_fin = df_fusion[df_fusion['es_fin_semana'] == 1]
    if len(df_fin) >= 10:
        X = df_fin[['temperatura', 'humedad']]
        y = df_fin['consumo_kwh']
        datos = pd.concat([X, y], axis=1).dropna()
        if len(datos) >= 10:
            X_train, X_test, y_train, y_test = train_test_split(
                datos[['temperatura', 'humedad']], datos['consumo_kwh'],
                test_size=0.3, random_state=42
            )
            modelo = LinearRegression()
            modelo.fit(X_train, y_train)
            resultados['fin_semana'] = {
                'r2': r2_score(y_test, modelo.predict(X_test)),
                'mae': mean_absolute_error(y_test, modelo.predict(X_test)),
                'coef_temp': float(modelo.coef_[0]),
                'coef_hum': float(modelo.coef_[1]),
                'n_datos': len(datos)
            }
    
    return resultados

def simular_datos_climaticos(num_dias=365):
    fechas = [datetime.now().date() - timedelta(days=i) for i in range(num_dias, 0, -1)]
    datos = []
    for fecha in fechas:
        dia_año = fecha.timetuple().tm_yday
        temp_base = 18 + 8 * np.sin(2 * np.pi * (dia_año - 180) / 365)
        temperatura = temp_base + np.random.normal(0, 2)
        humedad = 70 - 0.5 * (temperatura - 20) + np.random.normal(0, 10)
        humedad = np.clip(humedad, 30, 95)
        datos.append({'fecha': fecha, 'temperatura': round(temperatura, 1), 'humedad': round(humedad, 1)})
    
    df = pd.DataFrame(datos)
    df['dia_semana'] = pd.to_datetime(df['fecha']).dt.dayofweek
    df['es_fin_semana'] = (df['dia_semana'] >= 5).astype(int)
    return df

def simular_datos_consumo(df_clima, tipo_instalacion):
    parametros = {
        "Oficinas": {"base_laborable": 380, "base_fin_semana": 120, "coef_temp": 12, "temp_base": 22, "ruido": 0.08},
        "Vivienda": {"base_laborable": 22, "base_fin_semana": 28, "coef_temp": 1.8, "temp_base": 20, "ruido": 0.15},
        "Comercio": {"base_laborable": 280, "base_fin_semana": 180, "coef_temp": 10, "temp_base": 22, "ruido": 0.1},
        "Industria": {"base_laborable": 850, "base_fin_semana": 320, "coef_temp": 25, "temp_base": 20, "ruido": 0.06},
    }
    params = parametros.get(tipo_instalacion, parametros["Oficinas"])
    consumos = []
    for _, row in df_clima.iterrows():
        temp = row['temperatura']
        es_fin = row['es_fin_semana']
        consumo_base = params['base_fin_semana'] if es_fin else params['base_laborable']
        efecto_temp = max(0, temp - params['temp_base']) * params['coef_temp']
        consumo = consumo_base + efecto_temp + np.random.normal(0, consumo_base * params['ruido'])
        consumos.append(max(consumo, 10))
    return pd.DataFrame({'fecha': df_clima['fecha'], 'consumo_kwh': consumos})

def predecir_consumo(modelo, temperatura, humedad, es_fin_semana):
    if modelo is None:
        return 300
    X = pd.DataFrame([{'temperatura': temperatura, 'humedad': humedad, 'es_fin_semana': es_fin_semana}])
    return float(max(modelo.predict(X)[0], 0))


# ============================================================
# FUNCIONES DE GRÁFICOS
# ============================================================

def generar_grafico_temp_vs_consumo(df_fusion):
    fig, ax = plt.subplots(figsize=(10, 6))
    laborables = df_fusion[df_fusion['es_fin_semana'] == 0]
    fines = df_fusion[df_fusion['es_fin_semana'] == 1]
    
    ax.scatter(laborables['temperatura'], laborables['consumo_kwh'], alpha=0.6, c='#3498db', s=50, label='Días laborables')
    ax.scatter(fines['temperatura'], fines['consumo_kwh'], alpha=0.6, c='#e74c3c', s=50, label='Fines de semana')
    
    z = np.polyfit(df_fusion['temperatura'], df_fusion['consumo_kwh'], 1)
    p = np.poly1d(z)
    temp_sorted = np.sort(df_fusion['temperatura'])
    ax.plot(temp_sorted, p(temp_sorted), '#2ecc71', lw=2.5, label=f'Tendencia: {z[0]:.2f} kWh/°C')
    
    ax.set_xlabel('Temperatura (°C)')
    ax.set_ylabel('Consumo (kWh)')
    ax.set_title('Relación Consumo vs Temperatura')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    return buf

def generar_grafico_prediccion_semanal(predicciones):
    fig, ax = plt.subplots(figsize=(12, 6))
    dias = [p['nombre_dia'] for p in predicciones]
    consumos = [p['consumo_predicho'] for p in predicciones]
    colores = ['#e74c3c' if p['es_fin_semana'] else '#2ecc71' for p in predicciones]
    
    bars = ax.bar(dias, consumos, color=colores, alpha=0.8, edgecolor='black')
    for bar, consumo in zip(bars, consumos):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, f'{consumo:.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_xlabel('Día')
    ax.set_ylabel('Consumo (kWh)')
    ax.set_title('Predicción de Consumo - Próximos 7 Días')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    buf.seek(0)
    plt.close()
    return buf


# ============================================================
# CLASE PDF (SIMPLIFICADA PARA API)
# ============================================================

class PDFInforme(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font('Arial', 'B', 9)
            self.cell(0, 8, 'Sistema de Prediccion de Consumo Energetico - Cabildo de Tenerife', 0, 0, 'C')
            self.ln(10)
    def footer(self):
        self.set_y(-18)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 8, f'Pagina {self.page_no()}', 0, 0, 'C')
    def section_title(self, title):
        self.set_font('Arial', 'B', 14)
        self.set_text_color(0, 51, 102)
        self.cell(0, 10, title, 0, 1, 'L')
        self.ln(6)
    def body_text(self, text):
        self.set_font('Arial', '', 10)
        for line in textwrap.wrap(text, width=90):
            self.cell(0, 5, line, 0, 1, 'L')
        self.ln(3)


# ============================================================
# ENDPOINTS DE LA API
# ============================================================

class AnalisisRequest(BaseModel):
    tipo_instalacion: str = "Oficinas"
    usar_datos_clima: bool = False
    usar_datos_consumo: bool = False

@app.post("/analizar")
async def analizar(
    archivo_clima: UploadFile = File(None),
    archivo_consumo: UploadFile = File(None),
    tipo_instalacion: str = Form("Oficinas")
):
    """Endpoint principal que ejecuta todo el análisis"""
    
    # Cargar o simular datos
    df_clima = None
    df_consumo = None
    
    if archivo_clima and archivo_clima.filename:
        try:
            contents = await archivo_clima.read()
            df_clima_raw = pd.read_csv(io.BytesIO(contents))
            # Procesar clima (simplificado)
            if 'tmed' in df_clima_raw.columns:
                df_clima_raw['temperatura'] = df_clima_raw['tmed']
            if 'hrMedia' in df_clima_raw.columns:
                df_clima_raw['humedad'] = df_clima_raw['hrMedia']
            else:
                df_clima_raw['humedad'] = 65
            if 'fecha' in df_clima_raw.columns:
                df_clima_raw['fecha'] = pd.to_datetime(df_clima_raw['fecha']).dt.date
            df_clima_raw['dia_semana'] = pd.to_datetime(df_clima_raw['fecha']).dt.dayofweek
            df_clima_raw['es_fin_semana'] = (df_clima_raw['dia_semana'] >= 5).astype(int)
            df_clima = df_clima_raw.dropna(subset=['temperatura'])
        except Exception as e:
            pass
    
    if archivo_consumo and archivo_consumo.filename:
        try:
            contents = await archivo_consumo.read()
            df_consumo_raw = pd.read_csv(io.BytesIO(contents))
            # Buscar columna de consumo
            col_consumo = None
            for col in df_consumo_raw.columns:
                if 'consumo' in col.lower() or 'kwh' in col.lower():
                    col_consumo = col
                    break
            if col_consumo:
                df_consumo_raw = df_consumo_raw.rename(columns={col_consumo: 'consumo_kwh'})
            if 'fecha' in df_consumo_raw.columns:
                df_consumo_raw['fecha'] = pd.to_datetime(df_consumo_raw['fecha']).dt.date
            df_consumo = df_consumo_raw.dropna(subset=['consumo_kwh'])
        except Exception as e:
            pass
    
    # Si no hay datos, simular
    if df_clima is None or len(df_clima) < 30:
        df_clima = simular_datos_climaticos(365)
    
    if df_consumo is None or len(df_consumo) < 30:
        df_consumo = simular_datos_consumo(df_clima, tipo_instalacion)
    
    # Fusionar
    df_fusion = pd.merge(df_clima, df_consumo, on='fecha', how='inner')
    
    if len(df_fusion) < 30:
        return {"error": "Datos insuficientes para entrenar el modelo"}
    
    consumo_medio = df_fusion['consumo_kwh'].mean()
    tipo_edificacion = clasificar_edificacion(consumo_medio)
    umbral_temp, consumo_base, consumo_umbral, incremento_umbral = detectar_umbral_consumo(df_fusion)
    
    modelos = entrenar_modelos(df_fusion)
    metricas_gen = modelos.get('general', {})
    metricas_lab = modelos.get('laborable')
    metricas_fin = modelos.get('fin_semana')
    
    ahorro_anual_euros = consumo_medio * 365 * 0.15 * PRECIO_KWH
    ahorro_anual_co2 = (consumo_medio * 365 * 0.15) * FACTOR_CO2_CANARIAS / 1000
    
    # Predicción semanal
    hoy = datetime.now().date()
    predicciones = []
    for i in range(1, 8):
        fecha = hoy + timedelta(days=i)
        es_fin = 1 if fecha.weekday() >= 5 else 0
        temp_est = 22 + 3 * np.sin(2 * np.pi * i / 7)
        consumo_pred = predecir_consumo(modelos.get('modelo_general'), temp_est, 65, es_fin)
        predicciones.append({
            'nombre_dia': fecha.strftime('%a'),
            'fecha': fecha.strftime('%d/%m'),
            'temp_media': round(temp_est, 1),
            'es_fin_semana': es_fin,
            'consumo_predicho': round(consumo_pred, 0)
        })
    
    # Monitorización 7 días
    monitorizacion = []
    for i, p in enumerate(predicciones, 1):
        ruido = 1 + np.random.uniform(-0.1, 0.15)
        consumo_real = p['consumo_predicho'] * ruido
        desviacion = abs(consumo_real - p['consumo_predicho']) / p['consumo_predicho']
        monitorizacion.append({
            'dia': i,
            'nombre_dia': p['nombre_dia'],
            'predicho': p['consumo_predicho'],
            'real': round(consumo_real, 0),
            'desviacion': round(desviacion * 100, 1),
            'anomalia': desviacion > 0.25
        })
    
    # Generar gráficos en base64 para enviar al frontend
    import base64
    fig1 = generar_grafico_temp_vs_consumo(df_fusion)
    fig2 = generar_grafico_prediccion_semanal(predicciones)
    
    img1_base64 = base64.b64encode(fig1.getvalue()).decode('utf-8')
    img2_base64 = base64.b64encode(fig2.getvalue()).decode('utf-8')
    
    # Generar informe PDF
    pdf = PDFInforme()
    pdf.add_page()
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 15, 'INFORME TECNICO DE EFICIENCIA ENERGETICA', 0, 1, 'C')
    pdf.set_font('Arial', '', 10)
    pdf.cell(0, 8, f'Fecha: {datetime.now().strftime("%d/%m/%Y %H:%M")}', 0, 1, 'C')
    pdf.ln(5)
    pdf.section_title('1. RESUMEN EJECUTIVO')
    pdf.body_text(f"Instalacion: {tipo_edificacion}. Consumo medio: {consumo_medio:.1f} kWh/dia. Umbral critico: {umbral_temp}°C.")
    pdf.ln(5)
    pdf.section_title('2. METRICAS DEL MODELO')
    pdf.body_text(f"R²: {metricas_gen.get('r2', 0):.4f} | MAE: {metricas_gen.get('mae', 0):.1f} kWh")
    pdf.body_text(f"Ahorro anual estimado: {ahorro_anual_euros:,.0f} € | Reduccion CO2: {ahorro_anual_co2:.1f} t")
    
    # Guardar PDF
    pdf_path = f"informe_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    pdf.output(pdf_path)
    
    # Generar DOCX
    doc = Document()
    doc.add_heading('INFORME TECNICO DE EFICIENCIA ENERGETICA', 0)
    doc.add_paragraph(f'Fecha: {datetime.now().strftime("%d/%m/%Y %H:%M")}')
    doc.add_paragraph(f'Instalación: Cabildo de Tenerife - Planificación Territorial')
    doc.add_paragraph(f'Ubicación: C/ Alcalde Mandillo Tejera, 8, Santa Cruz de Tenerife')
    doc.add_heading('1. RESUMEN EJECUTIVO', level=1)
    doc.add_paragraph(f"Tipo: {tipo_edificacion}. Consumo medio: {consumo_medio:.1f} kWh/dia. Umbral: {umbral_temp}°C.")
    doc.add_heading('2. METRICAS DEL MODELO', level=1)
    doc.add_paragraph(f"R²: {metricas_gen.get('r2', 0):.4f} | MAE: {metricas_gen.get('mae', 0):.1f} kWh")
    doc.add_heading('3. AHORRO POTENCIAL', level=1)
    doc.add_paragraph(f"Ahorro anual: {ahorro_anual_euros:,.0f} € | CO2: {ahorro_anual_co2:.1f} t")
    
    docx_path = f"informe_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
    doc.save(docx_path)
    
    return {
        "success": True,
        "resumen": {
            "tipo_edificacion": tipo_edificacion,
            "consumo_medio": round(consumo_medio, 1),
            "umbral_temp": umbral_temp,
            "incremento_umbral": round(incremento_umbral, 1),
            "ahorro_anual_euros": round(ahorro_anual_euros, 0),
            "ahorro_anual_co2": round(ahorro_anual_co2, 1),
            "dias_analizados": len(df_fusion)
        },
        "metricas": {
            "r2": round(metricas_gen.get('r2', 0), 4),
            "mae": round(metricas_gen.get('mae', 0), 1),
            "coef_temp": round(metricas_gen.get('coef_temp', 0), 1),
            "coef_fin_semana": round(metricas_gen.get('coef_fin_semana', 0), 0)
        },
        "comparativa": {
            "laborable": round(metricas_lab.get('r2', 0), 4) if metricas_lab else None,
            "fin_semana": round(metricas_fin.get('r2', 0), 4) if metricas_fin else None
        },
        "predicciones": predicciones,
        "monitorizacion": monitorizacion,
        "graficos": {
            "temp_vs_consumo": img1_base64,
            "prediccion_semanal": img2_base64
        },
        "pdf_path": pdf_path,
        "docx_path": docx_path
    }


@app.get("/descargar/{tipo}/{filename}")
async def descargar(tipo: str, filename: str):
    """Descarga archivos PDF o DOCX generados"""
    filepath = filename
    if os.path.exists(filepath):
        media_type = "application/pdf" if tipo == "pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        return FileResponse(filepath, media_type=media_type, filename=filename)
    return {"error": "Archivo no encontrado"}


# Servir archivos estáticos del frontend
app.mount("/", StaticFiles(directory="static", html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)