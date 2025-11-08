from django.urls import path
from . import views

app_name = 'identifier'

urlpatterns = [
    path('register/', views.register, name='register'),
    path('login/', views.user_login, name='login'),
    path('logout/', views.user_logout, name='logout'),
    path('', views.upload_image, name='upload'),
    path('result/<int:pk>/', views.show_result, name='result'),
]
