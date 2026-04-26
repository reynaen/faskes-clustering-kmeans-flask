from flask import Flask, render_template, request
import pandas as pd
import os

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    data = None

    if request.method == 'POST':
        file = request.files['file']

        if file:
            df = pd.read_csv(file)

            # ambil tahun terbaru
            if 'tahun' in df.columns:
                df = df[df['tahun'] == df['tahun'].max()]

            # =====================
            # PIVOT
            # =====================
            df_pivot = df.pivot_table(
                index='kepemilikan',
                columns='fasilitas_kesehatan',
                values='jumlah_faskes',
                aggfunc='sum',
                fill_value=0
            )

            # =====================
            # NORMALISASI
            # =====================
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(df_pivot)

            # buat folder static
            if not os.path.exists("static"):
                os.makedirs("static")

            # =====================
            # ELBOW
            # =====================
            inertia = []
            k_range = range(1, 6)

            for k in k_range:
                kmeans = KMeans(n_clusters=k, random_state=42)
                kmeans.fit(X_scaled)
                inertia.append(kmeans.inertia_)

            plt.figure()
            plt.plot(k_range, inertia, marker='o', color='blue', label='Nilai Inertia')
            plt.xlabel('Jumlah Cluster (K)')
            plt.ylabel('Inertia')
            plt.title('Elbow Method')
            plt.legend()
            plt.savefig("static/elbow.png")
            plt.close()

            # =====================
            # KMEANS
            # =====================
            kmeans = KMeans(n_clusters=3, random_state=42)
            df_pivot['Cluster'] = kmeans.fit_predict(X_scaled)

            # =====================
            # CLUSTER PLOT
            # =====================
            plt.figure()

            if df_pivot.shape[1] >= 2:
                x = df_pivot.iloc[:, 0]
                y = df_pivot.iloc[:, 1]
                xlabel = df_pivot.columns[0]
                ylabel = df_pivot.columns[1]
            else:
                x = range(len(df_pivot))
                y = df_pivot.iloc[:, 0]
                xlabel = "Index"
                ylabel = df_pivot.columns[0]

            scatter = plt.scatter(x, y, c=df_pivot['Cluster'], cmap='viridis')

            plt.xlabel(xlabel)
            plt.ylabel(ylabel)
            plt.title("Grafik Clustering")

            plt.legend(*scatter.legend_elements(), title="Cluster")

            plt.savefig("static/cluster.png")
            plt.close()

            # =====================
            # PLOT DATA
            # =====================
            plt.figure()

            plt.scatter(x, y, color='blue', label='Data Fasilitas Kesehatan')

            plt.xlabel(xlabel)
            plt.ylabel(ylabel)
            plt.title("Plot Data (Sebelum Clustering)")

            plt.legend()

            plt.savefig("static/plot.png")
            plt.close()

            # =====================
            # KIRIM KE HTML
            # =====================
            df_result = df_pivot.reset_index()
            data = df_result.to_dict(orient='records')

    return render_template('index.html', data=data)


if __name__ == '__main__':
    app.run(debug=True)