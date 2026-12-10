import pandas as pd
import numpy as np
from urllib import request
from gensim.models import Word2Vec

def codeStuff():
    data = request.urlopen('https://storage.googleapis.com/maps-premium/dataset/yes_complete/train.txt')
    lines = data.read().decode("utf-8").split('\n')[2:]
    playlists = [s.rstrip().split() for s in lines if len(s.split()) > 1]
    songsFile = request.urlopen('https://storage.googleapis.com/maps-premium/dataset/yes_complete/song_hash.txt')
    songsFile = songsFile.read().decode("utf-8").split('\n')
    songs = [s.rstrip('\r\n').split('\t') for s in songsFile if s.strip()]
    songs = [row for row in songs if len(row) == 3]
    songsDF = pd.DataFrame(data=songs, columns=['id', 'title', 'artist'])
    songsDF = songsDF.set_index('id')
    songsDF.index = songsDF.index.str.strip()
    model = Word2Vec(playlists, vector_size = 32, window = 20, negative = 50, min_count = 1, workers = 2)
    while True:
        songID = input("Enter song ID: ")
        print(songsDF.loc[songID])
        similarSongs = np.array(model.wv.most_similar(positive = str(songID), topn = 3))[:,0]
        print(songsDF.loc[similarSongs])
#
if __name__ == '__main__':
    codeStuff()