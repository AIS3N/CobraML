from django.urls import path

from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('nba_classification', views.nba_classification, name='nba_classification'),
    path('ncaa_regression', views.ncaa_regression, name='ncaa_regression'),
    path('model_classification', views.model_classification, name='model_classification'),
    path('model_regression', views.model_regression, name='model_regression'),
    path('delete_model/<int:id>', views.delete_model, name='delete_model'),
    path('delete_model_reg/<int:id>', views.delete_model_reg, name='delete_model_reg'),
    path('upload/csv/', views.upload_csv, name='upload_csv'),
]
