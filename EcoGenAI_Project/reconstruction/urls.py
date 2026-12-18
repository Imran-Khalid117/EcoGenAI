from django.urls import path

from . import views


app_name = 'reconstruction'

urlpatterns = [
    path('', views.dataset_explorer, name='dataset-explorer'),
    path('datasets/', views.dataset_explorer, name='dataset-explorer-alias'),
]
