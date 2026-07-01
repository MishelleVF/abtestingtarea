
from surprise import Dataset
from surprise.dump import load as surprise_model_load
import numpy as np
import time
import torch
from torch import nn
import pandas as pd
import random
from uuid import uuid4
from flask import (
    Flask,
    session,
    request,
    redirect,
    url_for,
    render_template_string
)
from planout.experiment import SimpleExperiment
from planout.ops.random import *


class ModelExperiment(SimpleExperiment):
        def setup(self):
                self.set_log_file('model_abtest.log')
        def assign(self, params, userid):
                params.use_pytorch = BernoulliTrial(p=0.5, unit=userid)
                if params.use_pytorch:
                        params.model_type = 'pytorch'
                else:
                        params.model_type = 'surprise'

class MF(nn.Module):
        itr = 0
        
        def __init__(self, n_user, n_item, k=18, c_vector=1.0, c_bias=1.0):
                super(MF, self).__init__()
                self.k = k
                self.n_user = n_user
                self.n_item = n_item
                self.c_bias = c_bias
                self.c_vector = c_vector
                
                self.user = nn.Embedding(n_user, k)
                self.item = nn.Embedding(n_item, k)
                
                # We've added new terms here:
                self.bias_user = nn.Embedding(n_user, 1)
                self.bias_item = nn.Embedding(n_item, 1)
                self.bias = nn.Parameter(torch.ones(1))
        
        def __call__(self, train_x):
                user_id = train_x[:, 0]
                item_id = train_x[:, 1]
                vector_user = self.user(user_id)
                vector_item = self.item(item_id)
                
                # Pull out biases
                bias_user = self.bias_user(user_id).squeeze()
                bias_item = self.bias_item(item_id).squeeze()
                biases = (self.bias + bias_user + bias_item)
                
                ui_interaction = torch.sum(vector_user * vector_item, dim=1)
                
                # Add bias prediction to the interaction prediction
                prediction = ui_interaction + biases
                return prediction
        
        def loss(self, prediction, target):
                loss_mse = F.mse_loss(prediction, target.squeeze())
                
                # Add new regularization to the biases
                prior_bias_user =  l2_regularize(self.bias_user.weight) * self.c_bias
                prior_bias_item = l2_regularize(self.bias_item.weight) * self.c_bias
                
                prior_user =  l2_regularize(self.user.weight) * self.c_vector
                prior_item = l2_regularize(self.item.weight) * self.c_vector
                total = loss_mse + prior_user + prior_item + prior_bias_user + prior_bias_item
                return total

def get_top_n_pytorch(model,trainset,urid_input,n=10):
        
        testset = trainset.build_anti_testset()
        preds = []
        for urid, irid, _ in testset:
                if urid==urid_input:
                        preds.append((irid,float(model(torch.tensor([[int(trainset.to_inner_uid(urid)),
                                                                                                                    int(trainset.to_inner_iid(irid))]]
                                                                                                             ))
                                                                        ))
                                                )
        # Then sort the predictions and retrieve the n highest ones.
        preds.sort(key=lambda x: x[1], reverse=True)
        return preds[:n]


def get_top_n_surprise(model,trainset,urid_input,n=10):
        
        testset = trainset.build_anti_testset()
        preds = []
        for urid, irid, _ in testset:
                if urid==urid_input:
                        preds.append((irid,float(model.predict(urid, irid).est)))
        # Then sort the predictions and retrieve the n highest ones.
        preds.sort(key=lambda x: x[1], reverse=True)
        return preds[:n]


#Data
df = pd.read_csv('./movies.dat',sep="::",header=None,engine='python',encoding= 'unicode_escape')
df.columns = ['iid','name','genre']
df.set_index('iid',inplace=True)
data = Dataset.load_builtin('ml-100k')
trainset = data.build_full_trainset()

#Parameters for the pytorch model
lr = 1e-2
k = 10 #latent dimension
c_bias = 1e-6
c_vector = 1e-6

model_pytorch = MF(trainset.n_users, trainset.n_items, k=k, c_bias=c_bias, c_vector=c_vector)
model_pytorch.load_state_dict(torch.load('./pytorch_model'))
model_pytorch.eval()
_, model_surprise = surprise_model_load('./surprise_model')



app = Flask(__name__)

app.config.update(dict(
    DEBUG=True,
    SECRET_KEY='MODEL_TESTING_BY_THEJA_TULABANDHULA',
))


def get_movie_name_from_row(row):
    if 'name' in df.columns:
        return row['name']
    if 1 in df.columns:
        return row[1]
    return row.iloc[1]


def get_movie_genres_from_row(row):
    if 'genre' in df.columns:
        return row['genre']
    if 2 in df.columns:
        return row[2]
    return "Unknown"


def get_genres_for_movie(movie_name):
    for _, row in df.iterrows():
        name = get_movie_name_from_row(row)
        if name == movie_name:
            genres = get_movie_genres_from_row(row)
            if genres == "Unknown":
                return ["Unknown"]
            return str(genres).split('|')
    return ["Unknown"]

def get_similar_movies_by_genre(favorite_movie, n=10):
    favorite_genres = set(get_genres_for_movie(favorite_movie))

    if not favorite_genres:
        return []

    candidates = []

    for _, row in df.iterrows():
        movie_name = get_movie_name_from_row(row)
        movie_genres = set(str(get_movie_genres_from_row(row)).split('|'))

        if movie_name == favorite_movie:
            continue

        common_genres = favorite_genres.intersection(movie_genres)

        if len(common_genres) > 0:
            candidates.append((movie_name, len(common_genres), list(common_genres)))

    candidates = sorted(candidates, key=lambda x: x[1], reverse=True)

    return [movie_name for movie_name, _, _ in candidates[:n]]


@app.route('/', methods=["GET"])
def main():
    if 'userid' not in session:
        session['userid'] = str(random.choice(trainset.all_users()))
        session['recommendation_start_time'] = time.time()

    model_perf_exp = ModelExperiment(userid=session['userid'])
    model_type = model_perf_exp.get('model_type')

    resp = {}
    resp["success"] = False

    print("Modelo asignado:", model_type, "| Usuario:", session['userid'])

    try:
        if model_type == 'pytorch':
            user_ratings = get_top_n_pytorch(model_pytorch, trainset, session['userid'], n=10)
        elif model_type == 'surprise':
            user_ratings = get_top_n_surprise(model_surprise, trainset, session['userid'], n=10)
        else:
            user_ratings = []

        print(user_ratings)

        resp["response"] = []

        for (iid, _) in user_ratings:
            movie_id = int(iid)

            if movie_id in df.index:
                resp["response"].append(df.loc[movie_id, 'name'])

            resp["success"] = True


        favorite_movie = session.get('favorite_movie', None)
        favorite_position = session.get('favorite_position', None)
        favorite_genres = session.get('favorite_genres', None)

        similar_movies = []

        if favorite_movie:
            similar_movies = get_similar_movies_by_genre(favorite_movie, n=10)

            model_perf_exp.log_event('favorite_based_recommendations_shown', {
                'favorite_movie': favorite_movie,
                'favorite_position': favorite_position,
                'favorite_genres': favorite_genres,
                'num_recommendations': len(similar_movies)
            })

        return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>MovieFlix Recommendations</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    background: radial-gradient(circle at top, #2b0000, #050505 45%, #000);
                    margin: 0;
                    min-height: 100vh;
                    color: #fff;
                }

                .navbar {
                    padding: 24px 48px;
                    font-size: 32px;
                    font-weight: bold;
                    color: #e50914;
                    letter-spacing: 1px;
                }

                .container {
                    max-width: 1100px;
                    margin: 20px auto;
                    padding: 32px;
                }

                .hero {
                    background: linear-gradient(135deg, rgba(229, 9, 20, 0.95), rgba(20, 20, 20, 0.95));
                    padding: 35px;
                    border-radius: 18px;
                    box-shadow: 0 20px 50px rgba(0,0,0,0.55);
                    margin-bottom: 35px;
                }

                .hero h1 {
                    margin: 0 0 10px 0;
                    font-size: 34px;
                }

                .hero p {
                    margin: 0;
                    color: #f1f1f1;
                    font-size: 16px;
                }

                .badge {
                    display: inline-block;
                    background: #111;
                    padding: 6px 12px;
                    border-radius: 999px;
                    margin-top: 12px;
                    font-size: 13px;
                    color: #ccc;
                }

                .section-title {
                    font-size: 22px;
                    margin: 10px 0 18px;
                    color: #fff;
                }

                .hint {
                    color: #bbb;
                    font-size: 14px;
                    margin-top: -8px;
                    margin-bottom: 22px;
                }

                .movies-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
                    gap: 18px;
                    margin-bottom: 32px;
                }

                .movie-card {
                    background: #181818;
                    border-radius: 14px;
                    padding: 20px;
                    min-height: 120px;
                    box-shadow: 0 10px 25px rgba(0,0,0,0.45);
                    transition: transform 0.2s ease, background 0.2s ease, border 0.2s ease;
                    border: 1px solid rgba(255,255,255,0.08);
                    display: block;
                    color: #fff;
                    text-decoration: none;
                    opacity: 1;
                }

                .movie-card:hover {
                    transform: scale(1.04);
                    background: #252525;
                    border: 1px solid #e50914;
                    color: #fff;
                }

                .movie-number {
                    color: #e50914;
                    font-weight: bold;
                    font-size: 14px;
                    margin-bottom: 10px;
                }

                .movie-title {
                    font-size: 15px;
                    line-height: 1.4;
                    font-weight: bold;
                }

                .favorite-label {
                    margin-top: 18px;
                    font-size: 12px;
                    color: #aaa;
                }

                .favorite-box {
                    background: rgba(229, 9, 20, 0.18);
                    border: 1px solid rgba(229, 9, 20, 0.5);
                    padding: 20px;
                    border-radius: 16px;
                    margin-bottom: 30px;
                }

                .favorite-box strong {
                    color: #fff;
                }

                .rating-box {
                    background: rgba(255,255,255,0.08);
                    padding: 24px;
                    border-radius: 16px;
                    border: 1px solid rgba(255,255,255,0.1);
                }

                .rating-box p {
                    margin-top: 0;
                    color: #ddd;
                }

                input[type="text"] {
                    padding: 13px;
                    border-radius: 8px;
                    border: none;
                    outline: none;
                    width: 120px;
                    margin-right: 10px;
                    font-size: 16px;
                }

                input[type="submit"] {
                    padding: 13px 24px;
                    background-color: #e50914;
                    color: white;
                    border: none;
                    border-radius: 8px;
                    cursor: pointer;
                    font-weight: bold;
                }

                input[type="submit"]:hover {
                    background-color: #b20710;
                }

                .links {
                    margin-top: 24px;
                    display: flex;
                    flex-direction: column;
                    gap: 10px;
                }

                .links a {
                    color: #fff;
                    text-decoration: none;
                    opacity: 0.85;
                }

                .links a:hover {
                    color: #e50914;
                    opacity: 1;
                }
            </style>
        </head>

        <body>
            <div class="navbar">MovieFlix</div>

            <div class="container">
                <div class="hero">
                    <h1>Recomendaciones para ti</h1>
                    <p>Usuario {{ userid }} · Modelo usado: {{ model_type }}</p>
                    <span class="badge">Experimento A/B Testing activo</span>
                </div>

                {% if favorite_movie %}
                <div class="favorite-box">
                    <p>Tu película favorita seleccionada fue: <strong>{{ favorite_movie }}</strong></p>
                    <p>Géneros detectados: <strong>{{ favorite_genres }}</strong></p>
                </div>

                <h2 class="section-title">Nuevas recomendaciones basadas en tu favorita</h2>
                <p class="hint">Estas películas se generan usando géneros similares a tu película favorita.</p>

                <div class="movies-grid">
                    {% for movie_item in similar_movies %}
                    <div class="movie-card">
                        <div class="movie-number">#{{ loop.index }}</div>
                        <div class="movie-title">{{ movie_item }}</div>
                    </div>
                    {% endfor %}
                </div>
                {% endif %}

                <h2 class="section-title">Top 10 películas recomendadas por el modelo</h2>
                <p class="hint">Haz clic en la película que más te gusta. Esa selección se guardará como nueva métrica: película favorita.</p>

                <div class="movies-grid">
                    {% for movie_item in resp['response'] %}
                    <a class="movie-card" href="/favorite?movie={{ movie_item }}&position={{ loop.index }}&model_type={{ model_type }}">
                        <div class="movie-number">#{{ loop.index }}</div>
                        <div class="movie-title">{{ movie_item }}</div>
                        <div class="favorite-label">Seleccionar como favorita</div>
                    </a>
                    {% endfor %}
                </div>

                <div class="rating-box">
                    <p>Además, ¿qué calificación general le das a esta lista? Ingresa un número del 1 al 10.</p>

                    <form action="/rate" method="GET">
                        <input type="text" name="rate" placeholder="1 - 10">
                        <input type="submit" value="Enviar rating">
                    </form>

                    <div class="links">
                        <a href="/">↻ Recargar sin cambiar mi ID de usuario</a>
                        <a href="/reset">⟳ Reiniciar usuario y recibir otro tratamiento</a>
                    </div>
                </div>
            </div>
        </body>
        </html>
        """,
        userid=session['userid'],
        model_type=model_type,
        resp=resp,
        favorite_movie=favorite_movie,
        favorite_position=favorite_position,
        favorite_genres=favorite_genres,
        similar_movies=similar_movies
        )

    except Exception as e:
        print("Error en recomendaciones:", e)

        return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Error MovieFlix</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    background: radial-gradient(circle at top, #2b0000, #050505 45%, #000);
                    margin: 0;
                    min-height: 100vh;
                    color: #fff;
                    display: flex;
                    justify-content: center;
                    align-items: center;
                }

                .card {
                    background: #181818;
                    padding: 40px;
                    border-radius: 18px;
                    max-width: 560px;
                    text-align: center;
                    box-shadow: 0 20px 50px rgba(0,0,0,0.55);
                    border: 1px solid rgba(255,255,255,0.08);
                }

                h1 {
                    color: #e50914;
                }

                p {
                    color: #ddd;
                }

                a {
                    display: inline-block;
                    margin-top: 20px;
                    background: #e50914;
                    color: white;
                    padding: 13px 24px;
                    border-radius: 8px;
                    text-decoration: none;
                    font-weight: bold;
                }

                a:hover {
                    background: #b20710;
                }
            </style>
        </head>

        <body>
            <div class="card">
                <h1>No se pudieron cargar las recomendaciones</h1>
                <p>Ocurrió un error al generar la lista. Intenta recargar o reiniciar el usuario.</p>
                <a href="/">Volver a intentar</a>
            </div>
        </body>
        </html>
        """)


@app.route('/favorite')
def favorite():
    movie = request.args.get('movie')
    position = request.args.get('position')
    model_type = request.args.get('model_type')

    try:
        position_val = int(position)
        favorite_genres_list = get_genres_for_movie(movie)
        favorite_genres_text = "|".join(favorite_genres_list)

        session['favorite_movie'] = movie
        session['favorite_position'] = position_val
        session['favorite_genres'] = favorite_genres_text
        
        start_time = session.get('recommendation_start_time')
        time_to_click = None

        if start_time:
            time_to_click = round(time.time() - start_time, 2)

        model_perf_exp = ModelExperiment(userid=session['userid'])
        model_perf_exp.log_event('favorite_movie', {
            'movie': movie,
            'position': position_val,
            'model_type': model_type,
            'genres': favorite_genres_text,
            'time_to_click_seconds': time_to_click
        })

        return redirect(url_for('main'))

    except Exception as e:
        print("Error en favorite_movie:", e)

        return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Error al registrar favorita</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    background: radial-gradient(circle at top, #2b0000, #050505 45%, #000);
                    margin: 0;
                    min-height: 100vh;
                    color: #fff;
                    display: flex;
                    justify-content: center;
                    align-items: center;
                }

                .card {
                    background: #181818;
                    padding: 40px;
                    border-radius: 18px;
                    max-width: 520px;
                    text-align: center;
                    box-shadow: 0 20px 50px rgba(0,0,0,0.55);
                    border: 1px solid rgba(255,255,255,0.08);
                }

                h1 {
                    color: #e50914;
                }

                p {
                    color: #ddd;
                }

                a {
                    display: inline-block;
                    margin-top: 20px;
                    background: #e50914;
                    color: white;
                    padding: 13px 24px;
                    border-radius: 8px;
                    text-decoration: none;
                    font-weight: bold;
                }

                a:hover {
                    background: #b20710;
                }
            </style>
        </head>

        <body>
            <div class="card">
                <h1>No se pudo registrar</h1>
                <p>No se pudo guardar la película favorita. Inténtalo nuevamente.</p>
                <a href="/">Volver</a>
            </div>
        </body>
        </html>
        """)


@app.route('/reset')
def reset():
    session.clear()
    return redirect(url_for('main'))


@app.route('/rate')
def rate():
    rate_string = request.args.get('rate')

    try:
        rate_val = int(rate_string)
        assert rate_val > 0 and rate_val < 11

        model_perf_exp = ModelExperiment(userid=session['userid'])
        model_perf_exp.log_event('rate', {'rate_val': rate_val})

        return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Gracias por tu feedback</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    background: radial-gradient(circle at top, #2b0000, #050505 45%, #000);
                    margin: 0;
                    min-height: 100vh;
                    color: #fff;
                    display: flex;
                    justify-content: center;
                    align-items: center;
                }

                .card {
                    background: #181818;
                    padding: 40px;
                    border-radius: 18px;
                    max-width: 500px;
                    text-align: center;
                    box-shadow: 0 20px 50px rgba(0,0,0,0.55);
                    border: 1px solid rgba(255,255,255,0.08);
                }

                h1 {
                    color: #e50914;
                    margin-bottom: 10px;
                }

                p {
                    color: #ddd;
                    font-size: 16px;
                }

                .rating {
                    font-size: 52px;
                    font-weight: bold;
                    color: #e50914;
                    margin: 20px 0;
                }

                a {
                    display: inline-block;
                    margin-top: 20px;
                    background: #e50914;
                    color: white;
                    padding: 13px 24px;
                    border-radius: 8px;
                    text-decoration: none;
                    font-weight: bold;
                }

                a:hover {
                    background: #b20710;
                }
            </style>
        </head>

        <body>
            <div class="card">
                <h1>¡Gracias por tu feedback!</h1>
                <p>Tu rating fue:</p>
                <div class="rating">{{ rate_val }}/10</div>
                <p>Tu respuesta ya fue registrada para el experimento.</p>
                <a href="/">Volver a recomendaciones</a>
            </div>
        </body>
        </html>
        """, rate_val=rate_val)

    except Exception as e:
        print("Error en rating:", e)

        return render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Rating inválido</title>
            <style>
                body {
                    font-family: Arial, sans-serif;
                    background: radial-gradient(circle at top, #2b0000, #050505 45%, #000);
                    margin: 0;
                    min-height: 100vh;
                    color: #fff;
                    display: flex;
                    justify-content: center;
                    align-items: center;
                }

                .card {
                    background: #181818;
                    padding: 40px;
                    border-radius: 18px;
                    max-width: 520px;
                    text-align: center;
                    box-shadow: 0 20px 50px rgba(0,0,0,0.55);
                    border: 1px solid rgba(255,255,255,0.08);
                }

                h1 {
                    color: #e50914;
                }

                p {
                    color: #ddd;
                }

                a {
                    display: inline-block;
                    margin-top: 20px;
                    background: #e50914;
                    color: white;
                    padding: 13px 24px;
                    border-radius: 8px;
                    text-decoration: none;
                    font-weight: bold;
                }

                a:hover {
                    background: #b20710;
                }
            </style>
        </head>

        <body>
            <div class="card">
                <h1>Rating inválido</h1>
                <p>Tu calificación no se pudo procesar. Ingresa un número entre 1 y 10.</p>
                <a href="/">Intentar nuevamente</a>
            </div>
        </body>
        </html>
        """)


# start the flask app, allow remote connections
app.run(host='0.0.0.0')