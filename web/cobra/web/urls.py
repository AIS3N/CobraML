from django.urls import path

from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('dataset', views.dataset, name='dataset'),
    path('upload/csv/', views.upload_csv, name='upload_csv'),
]
