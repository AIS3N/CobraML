from django.db import models
from django.contrib.postgres.fields import ArrayField

class ModelX(models.Model):
    name = models.CharField(max_length=100)
    layers = models.IntegerField()
    neurons = models.IntegerField()
    dataset = models.FileField()
    #weights = ArrayField(models.IntegerField(), null=True)

class Weight(models.Model):
    value = models.IntegerField()
    model = models.ForeignKey(ModelX, on_delete=models.CASCADE)
