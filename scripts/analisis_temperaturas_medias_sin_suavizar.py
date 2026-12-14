# -*- coding: utf-8 -*-
"""
Created on Wed Feb 18 13:20:17 2026

@author: Pablo
"""

# -*- coding: utf-8 -*-
"""
ANÁLISIS DE TEMPERATURAS MEDIAS (SIN SUAVIZAR)
Períodos de 30 años: 1971-2000, 1981-2010, 1991-2020
CORREGIDO: Cada período incluye TODOS sus 30 años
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
plt.style.use('ggplot')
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
        return None
    
    print(f"✅ Encontrados {len(archivos)} archivos")
    
    # Lista para almacenar los DataFrames individuales
    dataframes = []
    
    for archivo in archivos:
        try:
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
    
    df_limpio = df.copy()
    
    # 1. Convertir fecha a datetime
    df_limpio['fecha'] = pd.to_datetime(df_limpio['fecha'])
    
    # 2. Extraer componentes de la fecha
    df_limpio['año'] = df_limpio['fecha'].dt.year
    df_limpio['mes'] = df_limpio['fecha'].dt.month
    df_limpio['dia'] = df_limpio['fecha'].dt.day
    df_limpio['dia_del_año'] = df_limpio['fecha'].dt.dayofyear
    
    # 3. Limpiar temperatura media
    if 'tmed' in df_limpio.columns:
        df_limpio['tmed'] = pd.to_numeric(
            df_limpio['tmed'].astype(str).str.replace(',', '.'), 
            errors='coerce'
        )
    
    # 4. Eliminar filas con temperaturas medias nulas
    df_limpio = df_limpio.dropna(subset=['tmed'])
    
    print(f"✅ Rango de fechas: {df_limpio['fecha'].min().date()} a {df_limpio['fecha'].max().date()}")
    print(f"✅ Registros válidos: {len(df_limpio)}")
    print(f"✅ Años cubiertos: {df_limpio['año'].min()} - {df_limpio['año'].max()}")
    
    return df_limpio

def crear_grafica_tmed_periodo_cruda(df, año_inicio, año_fin, ruta_guardado, limites_ejes=None):
    """
    Crea una gráfica para un período específico SIN SUAVIZAR
    Cada período se calcula independientemente con TODOS sus años
    """
    periodo_str = f"{año_inicio}-{año_fin}"
    
    # Filtrar datos del período (SIN EXCLUIR POR OTROS PERÍODOS)
    mask = (df['año'] >= año_inicio) & (df['año'] <= año_fin)
    datos_periodo = df[mask].copy()
    
    print(f"\n  📊 Generando gráfica para {periodo_str}: {len(datos_periodo)} registros")
    
    if len(datos_periodo) == 0:
        print(f"     ⚠ Sin datos para este período")
        return None
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # Agrupar por día del año para calcular estadísticas
    stats_diarias = datos_periodo.groupby('dia_del_año')['tmed'].agg([
        'mean', 'max', 'min', 'std', 'count'
    ]).reset_index()
    
    # Área sombreada para el rango (max-min)
    ax.fill_between(
        stats_diarias['dia_del_año'],
        stats_diarias['min'],
        stats_diarias['max'],
        alpha=0.15,
        color='#4B8BBE',
        label='Rango (máx - mín de las medias)'
    )
    
    # Línea de media cruda
    ax.plot(
        stats_diarias['dia_del_año'],
        stats_diarias['mean'],
        color='#2E86AB',
        linewidth=1.5,
        marker='o',
        markersize=2,
        linestyle='-',
        alpha=0.7,
        label='Media diaria'
    )
    
    # Línea de máxima cruda
    ax.plot(
        stats_diarias['dia_del_año'],
        stats_diarias['max'],
        color='#E71D36',
        linewidth=1,
        marker='^',
        markersize=2,
        linestyle='-',
        alpha=0.5,
        label='Máxima del período'
    )
    
    # Línea de mínima cruda
    ax.plot(
        stats_diarias['dia_del_año'],
        stats_diarias['min'],
        color='#2E933C',
        linewidth=1,
        marker='v',
        markersize=2,
        linestyle='-',
        alpha=0.5,
        label='Mínima del período'
    )
    
    # Configurar el gráfico
    años_en_periodo = sorted(datos_periodo['año'].unique())
    ax.set_title(f'Temperaturas Medias (SIN SUAVIZAR) - Período {periodo_str}\n'
                 f'({len(datos_periodo)} registros, {len(años_en_periodo)} años: {min(años_en_periodo)}-{max(años_en_periodo)})', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Día del Año', fontsize=12, fontweight='bold')
    ax.set_ylabel('Temperatura Media (°C)', fontsize=12, fontweight='bold')
    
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
    ax.legend(loc='upper right', fontsize=9)
    
    # Ajustar layout
    plt.tight_layout()
    
    # Guardar la gráfica
    nombre_archivo = f"tmed_{periodo_str.replace('-', '_')}_cruda.png"
    ruta_completa = os.path.join(ruta_guardado, nombre_archivo)
    fig.savefig(ruta_completa, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"     ✓ Guardada: {nombre_archivo}")
    print(f"     ✓ Años incluidos: {min(años_en_periodo)}-{max(años_en_periodo)} ({len(años_en_periodo)} años)")
    
    return ruta_completa

def crear_grafica_superpuesta_tmed_cruda(df, periodos, ruta_guardado):
    """
    Crea una gráfica con las medias de los tres períodos superpuestas
    Cada período se calcula independientemente
    """
    print(f"\n  📊 Creando gráfica superpuesta (sin suavizar)...")
    
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # Colores para cada período
    colores = [
        '#FF6B6B',  # Rojo para 1971-2000
        '#4ECDC4',  # Turquesa para 1981-2010
        '#45B7D1'   # Azul para 1991-2020
    ]
    
    # Calcular límites globales para todos los períodos
    temp_max_global = df['tmed'].max()
    temp_min_global = df['tmed'].min()
    margen = (temp_max_global - temp_min_global) * 0.1
    
    # Graficar cada período por separado
    for (año_inicio, año_fin, periodo_str), color in zip(periodos, colores):
        mask = (df['año'] >= año_inicio) & (df['año'] <= año_fin)
        datos_periodo = df[mask]
        
        if len(datos_periodo) > 0:
            stats = datos_periodo.groupby('dia_del_año')['tmed'].mean().reset_index()
            
            ax.plot(
                stats['dia_del_año'],
                stats['tmed'],
                color=color,
                linewidth=1.5,
                alpha=0.7,
                label=f'{periodo_str}'
            )
    
    # Configurar el gráfico
    ax.set_title('ESTACIÓN ALBACETE: COMPARACIÓN DE TEMPERATURAS MEDIAS (SIN SUAVIZAR)\nPeríodos de 30 años superpuestos', 
                 fontsize=16, fontweight='bold', pad=20)
    

    texto_estadisticas = "Temperatura media periodo:\n"
    for (año_inicio, año_fin, periodo_str), color in zip(periodos, colores):
        mask = (df['año'] >= año_inicio) & (df['año'] <= año_fin)
        media_periodo = df[mask]['tmed'].mean()  # Cambia 'tmed' por 'tmax' o 'tmin' según el script
        texto_estadisticas += f"{periodo_str}: {media_periodo:.2f}°C  "

    ax.text(0.02, 0.02, texto_estadisticas, transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.set_xlabel('Día del Año', fontsize=12, fontweight='bold')
    ax.set_ylabel('Temperatura Media (°C)', fontsize=12, fontweight='bold')
    
    # Configurar eje X con meses
    meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
             'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
    dias_mes = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    ax.set_xticks(dias_mes)
    ax.set_xticklabels(meses)
    
    ax.set_ylim(temp_min_global - margen, temp_max_global + margen)
    ax.set_xlim(0, 366)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    
    nombre_archivo = "tmed_comparativa_superpuesta_30a_cruda.png"
    ruta_completa = os.path.join(ruta_guardado, nombre_archivo)
    fig.savefig(ruta_completa, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"     ✓ Guardada: {nombre_archivo}")
    
    return ruta_completa

def crear_subplots_tmed_cruda(df, periodos, ruta_guardado):
    """
    Crea una gráfica con tres subplots (uno por período)
    Cada período se calcula independientemente
    """
    print(f"\n  📊 Creando subplots comparativos (sin suavizar)...")
    
    colores = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    # Calcular límites globales
    temp_max_global = df['tmed'].max()
    temp_min_global = df['tmed'].min()
    margen = (temp_max_global - temp_min_global) * 0.1
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 18), sharex=True, sharey=True)
    
    for idx, ((año_inicio, año_fin, periodo_str), ax, color) in enumerate(zip(periodos, axes, colores)):
        mask = (df['año'] >= año_inicio) & (df['año'] <= año_fin)
        datos_periodo = df[mask]
        
        if len(datos_periodo) > 0:
            stats = datos_periodo.groupby('dia_del_año')['tmed'].agg(['mean', 'max', 'min']).reset_index()
            
            # Rango
            ax.fill_between(
                stats['dia_del_año'],
                stats['min'],
                stats['max'],
                alpha=0.15,
                color=color
            )
            
            # Media
            ax.plot(
                stats['dia_del_año'],
                stats['mean'],
                color=color,
                linewidth=1.5,
                marker='.',
                markersize=1,
                alpha=0.8,
                label='Media'
            )
            
            # Máximas y mínimas
            ax.plot(stats['dia_del_año'], stats['max'], 
                   color=color, linestyle='-', linewidth=0.8, alpha=0.4, label='Máx')
            ax.plot(stats['dia_del_año'], stats['min'], 
                   color=color, linestyle='-', linewidth=0.8, alpha=0.4, label='Mín')
            
            años_en_periodo = sorted(datos_periodo['año'].unique())
            ax.set_title(f'Período {periodo_str} - {len(años_en_periodo)} años ({min(años_en_periodo)}-{max(años_en_periodo)})', 
                        fontsize=14, fontweight='bold')
            ax.set_ylabel('Tª Media (°C)', fontsize=11)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.legend(loc='upper right', ncol=3, fontsize=9)
            ax.set_ylim(temp_min_global - margen, temp_max_global + margen)
            
            if idx == 2:
                meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
                         'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
                dias_mes = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
                ax.set_xticks(dias_mes)
                ax.set_xticklabels(meses)
                ax.set_xlabel('Día del Año', fontsize=12, fontweight='bold')
    
    plt.suptitle('TEMPERATURAS MEDIAS (SIN SUAVIZAR) - COMPARACIÓN POR PERÍODOS DE 30 AÑOS', 
                 fontsize=18, fontweight='bold', y=0.95)
    plt.tight_layout()
    
    nombre_archivo = "tmed_subplots_30a_cruda.png"
    ruta_completa = os.path.join(ruta_guardado, nombre_archivo)
    fig.savefig(ruta_completa, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"     ✓ Guardada: {nombre_archivo}")
    
    return ruta_completa

def main():
    """
    Función principal del programa
    """
    print("\n" + "=" * 60)
    print("ANÁLISIS DE TEMPERATURAS MEDIAS (SIN SUAVIZAR) - PERÍODOS DE 30 AÑOS")
    print("=" * 60)
    print("Períodos:1981-2010, 1991-2020")
    print("(Cada período incluye TODOS sus 30 años)")
    print("=" * 60)
    
    # Ruta a la carpeta de datos (MODIFICA ESTO SEGÚN TUS DATOS)
    # ----------------------------------------------------------
    import os
    ruta_carpeta = os.environ.get("STATION_DATA_DIR", os.path.join("data", "Datos_albacete"))
    # ----------------------------------------------------------
    
    print(f"📁 Carpeta de datos: {ruta_carpeta}")
    
    # Verificar que la carpeta existe
    if not os.path.exists(ruta_carpeta):
        print(f"❌ La carpeta {ruta_carpeta} no existe")
        print("Por favor, verifica la ruta o modifícala en el código")
        return
    
    # 1. Cargar datos
    df_raw = cargar_datos(ruta_carpeta)
    if df_raw is None:
        return
    
    # 2. Limpiar datos
    df_limpio = limpiar_datos(df_raw)
    
    # 3. Definir períodos (cada uno con sus 30 años)
    periodos = [
        #(1971, 2000, '1971-2000'),
        (1981, 2010, '1981-2010'),
        (1991, 2020, '1991-2020')
    ]
    
    # 4. Verificar disponibilidad de datos para cada período
    print("\n" + "=" * 60)
    print("VERIFICANDO DATOS POR PERÍODO:")
    print("=" * 60)
    
    for año_inicio, año_fin, periodo_str in periodos:
        mask = (df_limpio['año'] >= año_inicio) & (df_limpio['año'] <= año_fin)
        datos_periodo = df_limpio[mask]
        años_disponibles = sorted(datos_periodo['año'].unique())
        
        print(f"\n📊 {periodo_str}:")
        print(f"   • Registros: {len(datos_periodo)}")
        print(f"   • Años disponibles: {len(años_disponibles)}/{año_fin - año_inicio + 1}")
        if años_disponibles:
            print(f"   • Rango: {min(años_disponibles)}-{max(años_disponibles)}")
            
            # Mostrar años faltantes si los hay
            años_esperados = set(range(año_inicio, año_fin + 1))
            años_faltantes = sorted(años_esperados - set(años_disponibles))
            if años_faltantes:
                print(f"   • ⚠ Años faltantes: {años_faltantes}")
    
    # 5. Calcular límites globales (usando TODOS los datos)
    temp_max_global = df_limpio['tmed'].max()
    temp_min_global = df_limpio['tmed'].min()
    margen = (temp_max_global - temp_min_global) * 0.1
    limites_globales = [(0, 366), (temp_min_global - margen, temp_max_global + margen)]
    
    print(f"\n📊 Escala común para todas las gráficas:")
    print(f"   Eje Y: {temp_min_global - margen:.1f}°C a {temp_max_global + margen:.1f}°C")
    
    # 6. Generar gráficas
    print("\n" + "=" * 60)
    print("GENERANDO GRÁFICAS...")
    print("=" * 60)
    
    archivos_generados = []
    
    # Individuales (cada período con TODOS sus años)
    for año_inicio, año_fin, periodo_str in periodos:
        ruta = crear_grafica_tmed_periodo_cruda(
            df_limpio, año_inicio, año_fin, ruta_carpeta, limites_globales
        )
        if ruta:
            archivos_generados.append(ruta)
    
    # Superpuesta
    ruta = crear_grafica_superpuesta_tmed_cruda(df_limpio, periodos, ruta_carpeta)
    archivos_generados.append(ruta)
    
    # Subplots
    ruta = crear_subplots_tmed_cruda(df_limpio, periodos, ruta_carpeta)
    archivos_generados.append(ruta)
    
    # 7. Estadísticas resumen
    print("\n" + "=" * 60)
    print("ESTADÍSTICAS RESUMEN")
    print("=" * 60)
    
    for año_inicio, año_fin, periodo_str in periodos:
        mask = (df_limpio['año'] >= año_inicio) & (df_limpio['año'] <= año_fin)
        datos = df_limpio[mask]
        
        if len(datos) > 0:
            años = sorted(datos['año'].unique())
            print(f"\n📊 Período {periodo_str} ({len(años)} años):")
            print(f"   • Media del período: {datos['tmed'].mean():.2f}°C")
            print(f"   • Máxima absoluta: {datos['tmed'].max():.2f}°C")
            print(f"   • Mínima absoluta: {datos['tmed'].min():.2f}°C")
            print(f"   • Desviación estándar: {datos['tmed'].std():.2f}°C")
    
    print("\n" + "=" * 60)
    print("✅ ¡PROCESO COMPLETADO!")
    print("=" * 60)
    print(f"\n📁 Gráficas guardadas en: {ruta_carpeta}")
    print("\n📈 Archivos generados:")
    for archivo in archivos_generados:
        print(f"   • {os.path.basename(archivo)}")

if __name__ == "__main__":
    main()