# -*- coding: utf-8 -*-
"""
Created on Wed Feb 18 12:20:56 2026

@author: Pablo
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuración de estilo para las gráficas
plt.style.use('ggplot')  # Estilo seguro y atractivo
sns.set_palette("husl")

def cargar_datos(ruta_carpeta):
    """
    Carga todos los archivos JSON de la carpeta y los combina en un DataFrame
    """
    print("=" * 60)
    print("CARGANDO DATOS METEOROLÓGICOS")
    print("=" * 60)
    
    # Buscar todos los archivos .txt en la carpeta
    patron = os.path.join(ruta_carpeta, "*.txt")
    archivos = glob.glob(patron)
    
    if not archivos:
        print(f"❌ No se encontraron archivos .txt en: {ruta_carpeta}")
        print("Verifica que la ruta sea correcta")
        return None
    
    print(f"✅ Encontrados {len(archivos)} archivos")
    
    # Lista para almacenar los DataFrames individuales
    dataframes = []
    
    for archivo in archivos:
        try:
            # Leer el archivo JSON
            df_temp = pd.read_json(archivo)
            dataframes.append(df_temp)
            print(f"  ✓ Cargado: {os.path.basename(archivo)} ({len(df_temp)} registros)")
        except Exception as e:
            print(f"  ⚠ Error en {os.path.basename(archivo)}: {e}")
    
    # Combinar todos los DataFrames
    if dataframes:
        df_completo = pd.concat(dataframes, ignore_index=True)
        print(f"\n✅ Total registros combinados: {len(df_completo)}")
        return df_completo
    else:
        print("❌ No se pudo cargar ningún archivo")
        return None

def limpiar_datos(df):
    """
    Limpia y transforma los datos para su análisis
    """
    print("\n" + "=" * 60)
    print("LIMPIANDO Y TRANSFORMANDO DATOS")
    print("=" * 60)
    
    # Hacer una copia para no modificar el original
    df_limpio = df.copy()
    
    # 1. Convertir fecha a datetime
    df_limpio['fecha'] = pd.to_datetime(df_limpio['fecha'])
    
    # 2. Extraer componentes de la fecha
    df_limpio['año'] = df_limpio['fecha'].dt.year
    df_limpio['mes'] = df_limpio['fecha'].dt.month
    df_limpio['dia'] = df_limpio['fecha'].dt.day
    df_limpio['dia_del_año'] = df_limpio['fecha'].dt.dayofyear
    
    # 3. Columnas de temperatura a limpiar
    columnas_temp = ['tmed', 'tmin', 'tmax']
    
    for col in columnas_temp:
        if col in df_limpio.columns:
            # Reemplazar coma por punto y convertir a numérico
            df_limpio[col] = pd.to_numeric(
                df_limpio[col].astype(str).str.replace(',', '.'), 
                errors='coerce'
            )
    
    # 4. Eliminar filas con temperaturas nulas
    df_limpio = df_limpio.dropna(subset=['tmed', 'tmin', 'tmax'])
    
    print(f"✅ Rango de fechas: {df_limpio['fecha'].min().date()} a {df_limpio['fecha'].max().date()}")
    print(f"✅ Registros válidos: {len(df_limpio)}")
    print(f"✅ Años cubiertos: {df_limpio['año'].min()} - {df_limpio['año'].max()}")
    
    return df_limpio

def asignar_periodos(df):
    """
    Asigna cada registro a su período de 20 años correspondiente
    """
    print("\n" + "=" * 60)
    print("ASIGNANDO PERÍODOS DE 20 AÑOS")
    print("=" * 60)
    
    # Definir los períodos
    condiciones = [
        (df['año'] >= 1967) & (df['año'] <= 1986),
        (df['año'] >= 1987) & (df['año'] <= 2006),
        (df['año'] >= 2007) & (df['año'] <= 2025)
    ]
    
    periodos = ['1967-1986', '1987-2006', '2007-2025']
    
    df['periodo'] = np.select(condiciones, periodos, default='Otros')
    
    # Filtrar solo los períodos que nos interesan
    df_periodos = df[df['periodo'].isin(periodos)].copy()
    
    # Mostrar estadísticas por período
    for periodo in periodos:
        count = len(df_periodos[df_periodos['periodo'] == periodo])
        años = df_periodos[df_periodos['periodo'] == periodo]['año'].unique()
        print(f"  📊 {periodo}: {count} registros ({len(años)} años)")
    
    return df_periodos

def crear_grafica_temperaturas(df, periodo, tipo_temp, ruta_guardado, limites_ejes=None):
    """
    Crea una gráfica para un período específico con ejes consistentes
    """
    # Filtrar datos del período
    datos_periodo = df[df['periodo'] == periodo].copy()
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # Diccionario para títulos y colores
    titulos = {
        'tmed': 'Temperatura Media',
        'tmin': 'Temperatura Mínima',
        'tmax': 'Temperatura Máxima'
    }
    colores = {
        'tmed': '#2E86AB',
        'tmin': '#A23B72',
        'tmax': '#F18F01'
    }
    
    # Agrupar por día del año para calcular estadísticas
    stats_diarias = datos_periodo.groupby('dia_del_año')[tipo_temp].agg([
        'mean', 'std', 'min', 'max'
    ]).reset_index()
    
    # Calcular media móvil para suavizar (ventana de 15 días)
    stats_diarias['mean_suavizada'] = stats_diarias['mean'].rolling(window=15, center=True).mean()
    
    # Crear el gráfico
    # Banda de desviación estándar
    ax.fill_between(
        stats_diarias['dia_del_año'],
        stats_diarias['mean'] - stats_diarias['std'],
        stats_diarias['mean'] + stats_diarias['std'],
        alpha=0.2,
        color=colores[tipo_temp],
        label=f'±1 Desviación Estándar'
    )
    
    # Línea de media suavizada
    ax.plot(
        stats_diarias['dia_del_año'],
        stats_diarias['mean_suavizada'],
        color=colores[tipo_temp],
        linewidth=2.5,
        label=f'Media suavizada (ventana 15 días)'
    )
    
    # Línea de media sin suavizar (más transparente)
    ax.plot(
        stats_diarias['dia_del_año'],
        stats_diarias['mean'],
        color=colores[tipo_temp],
        linewidth=1,
        alpha=0.3,
        label='Media diaria'
    )
    
    # Configurar el gráfico
    ax.set_title(f'{titulos[tipo_temp]} - Período {periodo}\n({len(datos_periodo)} registros, {len(datos_periodo["año"].unique())} años)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Día del Año', fontsize=12, fontweight='bold')
    ax.set_ylabel('Temperatura (°C)', fontsize=12, fontweight='bold')
    
    # Configurar eje X con nombres de meses
    meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
             'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
    dias_mes = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    ax.set_xticks(dias_mes)
    ax.set_xticklabels(meses)
    
    # Aplicar límites de ejes si se proporcionan
    if limites_ejes:
        ax.set_xlim(limites_ejes[0])
        ax.set_ylim(limites_ejes[1])
    
    # Añadir cuadrícula
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Añadir leyenda
    ax.legend(loc='upper right', fontsize=10)
    
    # Ajustar layout
    plt.tight_layout()
    
    # Guardar la gráfica
    nombre_archivo = f"temperatura_{tipo_temp}_{periodo.replace('-', '_')}.png"
    ruta_completa = os.path.join(ruta_guardado, nombre_archivo)
    fig.savefig(ruta_completa, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    return ruta_completa

def crear_grafica_comparativa(df, ruta_guardado):
    """
    Crea una gráfica comparativa de los tres períodos superpuestos
    con la misma escala que las individuales
    """
    print(f"\n  📊 Creando gráfica comparativa superpuesta...")
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # Colores para cada período
    colores_periodos = {
        '1967-1986': '#FF6B6B',  # Rojo claro
        '1987-2006': '#4ECDC4',  # Turquesa
        '2007-2025': '#45B7D1'   # Azul claro
    }
    
    # Calcular límites globales de temperatura para mantener consistencia
    temp_min_global = df['tmed'].min()
    temp_max_global = df['tmed'].max()
    margen = (temp_max_global - temp_min_global) * 0.1  # 10% de margen
    
    # Guardar todas las líneas para la leyenda
    lineas = []
    nombres = []
    
    # Graficar cada período
    for periodo, color in colores_periodos.items():
        datos_periodo = df[df['periodo'] == periodo]
        
        if len(datos_periodo) > 0:
            # Calcular estadísticas diarias
            stats = datos_periodo.groupby('dia_del_año')['tmed'].agg(['mean', 'std']).reset_index()
            stats['mean_suavizada'] = stats['mean'].rolling(window=15, center=True).mean()
            
            # Línea principal (media suavizada)
            linea, = ax.plot(
                stats['dia_del_año'],
                stats['mean_suavizada'],
                color=color,
                linewidth=2.5,
                label=f'{periodo}'
            )
            lineas.append(linea)
            nombres.append(periodo)
            
            # Banda de desviación estándar (más transparente)
            ax.fill_between(
                stats['dia_del_año'],
                stats['mean'] - stats['std'],
                stats['mean'] + stats['std'],
                alpha=0.15,
                color=color
            )
    
    # Configurar el gráfico
    ax.set_title('COMPARACIÓN DE TEMPERATURAS MEDIAS POR PERÍODOS DE 20 AÑOS\n(Líneas: medias suavizadas, Bandas: ±1 desviación estándar)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Día del Año', fontsize=12, fontweight='bold')
    ax.set_ylabel('Temperatura Media (°C)', fontsize=12, fontweight='bold')
    
    # Configurar eje X con nombres de meses
    meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
             'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
    dias_mes = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    ax.set_xticks(dias_mes)
    ax.set_xticklabels(meses)
    
    # Establecer límites consistentes del eje Y
    ax.set_ylim(temp_min_global - margen, temp_max_global + margen)
    ax.set_xlim(0, 366)
    
    # Añadir cuadrícula
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Añadir leyenda
    ax.legend(loc='upper right', fontsize=11)
    
    # Añadir texto explicativo
    ax.text(0.02, 0.98, 'Las bandas muestran la variabilidad dentro de cada período', 
            transform=ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Guardar la gráfica
    nombre_archivo = "comparativa_superpuesta_20_años.png"
    ruta_completa = os.path.join(ruta_guardado, nombre_archivo)
    fig.savefig(ruta_completa, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    return ruta_completa

def crear_subplots_comparativa(df, ruta_guardado):
    """
    Crea una gráfica con tres subplots (uno por período) compartiendo ejes
    """
    print(f"\n  📊 Creando gráfica de subplots (tres paneles)...")
    
    periodos_esperados = ['1967-1986', '1987-2006', '2007-2025']
    colores_periodos = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    # Calcular límites globales de temperatura
    temp_min_global = df['tmed'].min()
    temp_max_global = df['tmed'].max()
    margen = (temp_max_global - temp_min_global) * 0.1
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 18), sharex=True, sharey=True)
    
    for idx, (ax, periodo) in enumerate(zip(axes, periodos_esperados)):
        if periodo in df['periodo'].unique():
            datos_periodo = df[df['periodo'] == periodo]
            
            # Calcular estadísticas diarias
            stats = datos_periodo.groupby('dia_del_año')['tmed'].agg(['mean', 'std']).reset_index()
            stats['mean_suavizada'] = stats['mean'].rolling(window=15, center=True).mean()
            
            # Gráfico
            ax.fill_between(
                stats['dia_del_año'],
                stats['mean'] - stats['std'],
                stats['mean'] + stats['std'],
                alpha=0.2,
                color=colores_periodos[idx]
            )
            
            ax.plot(
                stats['dia_del_año'],
                stats['mean_suavizada'],
                color=colores_periodos[idx],
                linewidth=2.5,
                label=f'Media {periodo}'
            )
            
            # Configuración
            ax.set_title(f'Período {periodo}', fontsize=14, fontweight='bold')
            ax.set_ylabel('Temperatura (°C)', fontsize=11)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.legend(loc='upper right')
            ax.set_ylim(temp_min_global - margen, temp_max_global + margen)
            
            # Configurar eje X con meses
            if idx == 2:  # Solo el último subplot tiene etiquetas X
                meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
                         'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
                dias_mes = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
                ax.set_xticks(dias_mes)
                ax.set_xticklabels(meses)
                ax.set_xlabel('Día del Año', fontsize=12, fontweight='bold')
    
    plt.suptitle('COMPARACIÓN DE TEMPERATURAS MEDIAS POR PERÍODOS DE 20 AÑOS', 
                 fontsize=18, fontweight='bold', y=0.95)
    plt.tight_layout()
    
    # Guardar la gráfica
    nombre_archivo = "subplots_comparativa_20_años.png"
    ruta_completa = os.path.join(ruta_guardado, nombre_archivo)
    fig.savefig(ruta_completa, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    return ruta_completa

def main():
    """
    Función principal del programa
    """
    print("\n" + "=" * 60)
    print("ANÁLISIS DE TEMPERATURAS POR PERÍODOS DE 20 AÑOS")
    print("=" * 60)
    
    # Ruta a la carpeta de datos (escritorio del usuario)
    import os
    ruta_carpeta = os.environ.get("STATION_DATA_DIR", os.path.join("data", "Datos_aeropuerto"))
    
    print(f"📁 Carpeta de datos: {ruta_carpeta}")
    
    # Verificar que la carpeta existe
    if not os.path.exists(ruta_carpeta):
        print(f"❌ La carpeta {ruta_carpeta} no existe")
        print("Por favor, verifica que la carpeta 'Datos_aeropuerto' esté en el escritorio")
        return
    
    # 1. Cargar datos
    df_raw = cargar_datos(ruta_carpeta)
    if df_raw is None:
        return
    
    # 2. Limpiar datos
    df_limpio = limpiar_datos(df_raw)
    
    # 3. Asignar períodos
    df_final = asignar_periodos(df_limpio)
    
    # 4. Verificar que tenemos datos para todos los períodos
    periodos_encontrados = df_final['periodo'].unique()
    periodos_esperados = ['1967-1986', '1987-2006', '2007-2025']
    
    print("\n" + "=" * 60)
    print("PERÍODOS ENCONTRADOS:")
    for periodo in periodos_esperados:
        if periodo in periodos_encontrados:
            años = df_final[df_final['periodo'] == periodo]['año'].unique()
            print(f"  ✅ {periodo}: {len(años)} años ({min(años)}-{max(años)})")
        else:
            print(f"  ⚠ {periodo}: No hay datos")
    
    # 5. Calcular límites globales de temperatura
    temp_min_global = df_final['tmed'].min()
    temp_max_global = df_final['tmed'].max()
    margen = (temp_max_global - temp_min_global) * 0.1
    limites_globales = [(0, 366), (temp_min_global - margen, temp_max_global + margen)]
    
    print(f"\n📊 Escala común para todas las gráficas:")
    print(f"   Eje Y (temperatura): {temp_min_global - margen:.1f}°C a {temp_max_global + margen:.1f}°C")
    
    # 6. Crear gráficas individuales
    print("\n" + "=" * 60)
    print("GENERANDO GRÁFICAS...")
    print("=" * 60)
    print(f"📁 Las gráficas se guardarán en: {ruta_carpeta}")
    
    archivos_generados = []
    
    # Gráficas para temperatura media de cada período
    for periodo in periodos_esperados:
        if periodo in periodos_encontrados:
            print(f"\n  📊 Creando gráfica para período {periodo}...")
            ruta = crear_grafica_temperaturas(df_final, periodo, 'tmed', ruta_carpeta, limites_globales)
            archivos_generados.append(ruta)
            print(f"     ✓ Guardada: {os.path.basename(ruta)}")
    
    # 7. Crear gráfica comparativa superpuesta
    ruta = crear_grafica_comparativa(df_final, ruta_carpeta)
    archivos_generados.append(ruta)
    print(f"     ✓ Guardada: {os.path.basename(ruta)}")
    
    # 8. Crear subplots comparativa
    ruta = crear_subplots_comparativa(df_final, ruta_carpeta)
    archivos_generados.append(ruta)
    print(f"     ✓ Guardada: {os.path.basename(ruta)}")
    
    # 9. Mostrar estadísticas resumen
    print("\n" + "=" * 60)
    print("ESTADÍSTICAS RESUMEN")
    print("=" * 60)
    
    for periodo in periodos_esperados:
        if periodo in periodos_encontrados:
            datos_periodo = df_final[df_final['periodo'] == periodo]
            print(f"\n📊 Período {periodo}:")
            print(f"   Temperatura media: {datos_periodo['tmed'].mean():.2f}°C")
            print(f"   Tª mínima promedio: {datos_periodo['tmin'].mean():.2f}°C")
            print(f"   Tª máxima promedio: {datos_periodo['tmax'].mean():.2f}°C")
            print(f"   Rango de años: {datos_periodo['año'].min()} - {datos_periodo['año'].max()}")
            print(f"   Variabilidad (desv. estándar): {datos_periodo['tmed'].std():.2f}°C")
    
    print("\n" + "=" * 60)
    print("✅ ¡PROCESO COMPLETADO!")
    print("=" * 60)
    print(f"\n📁 Las gráficas se han guardado en:")
    print(f"   {ruta_carpeta}")
    print("\n📈 Archivos generados:")
    for archivo in archivos_generados:
        print(f"   • {os.path.basename(archivo)}")

if __name__ == "__main__":
    main()