from django.db import models

# Create your models here.
from django.db import models

class PlantPrediction(models.Model):
    image = models.ImageField(upload_to='uploads/')
    predicted_class = models.CharField(max_length=200, blank=True)
    confidence_score = models.FloatField(blank=True, null=True)
    plant_info = models.TextField(blank=True)
    is_medicinal = models.BooleanField(default=True)
    timestamp = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.predicted_class} - {self.confidence_score}"

