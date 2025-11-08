from django import forms
from .models import PlantPrediction
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm

class ImageUploadForm(forms.ModelForm):
    class Meta:
        model = PlantPrediction
        fields = ['image']