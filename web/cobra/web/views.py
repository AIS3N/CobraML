from django.http import HttpResponse
from django.template import loader
from .forms import *
from .models import *
import numpy as np
from .mlp import trainMLP, predictMLP, trainRegressionMLP, predictRegressionMLP
from .mlpaccuracy import MLPAccuracy
from django.shortcuts import redirect

def index(request):
    template = loader.get_template('web/index.html')
    form = PlayerPotentialForm()
    Player = {}
    if request.method == 'POST':
        form = PlayerPotentialForm(request.POST)
        print("post")
        if form.is_valid():
            print("form valid")
            model_classification = form.cleaned_data["model_classification"]
            model_regression = form.cleaned_data["model_regression"]
            name = form.cleaned_data["name"]
            pts = form.cleaned_data["pts"]
            ast = form.cleaned_data["ast"]
            reb = form.cleaned_data["reb"]
            stl = form.cleaned_data["stl"]
            blk = form.cleaned_data["blk"]
            tov = form.cleaned_data["tov"]
            fg = form.cleaned_data["fgp"]

            W_reg = WeightReg.objects.filter(model=model_regression)
            W_class = Weight.objects.filter(model=model_classification)
            ModelCarac_reg = [model_regression.inputs, model_regression.neurons, model_regression.layers, 7]
            ModelCarac_class = [model_classification.inputs, model_classification.neurons, model_classification.layers, 5]

            w_list_reg = [item.value for item in W_reg]
            w_list_class = [item.value for item in W_class]
            PlayerData = [fg, reb, ast, stl, blk, tov, pts]
            res = predictRegressionMLP(w_list_reg, PlayerData, ModelCarac_reg)
            PlayerDataPredicted = [50, res[0], res[1], res[2], res[3], res[4], res[5], res[6]]
            res_classification = predictMLP(w_list_class, PlayerDataPredicted, ModelCarac_class)
            class_predicted = res_classification.index(max(res_classification)) + 1
            Player = {
                "name" : name,
                "class" : class_predicted,
                "pts" : res[6],
                "ast" : res[2],
                "reb" : res[1],
                "stl" : res[3],
                "blk" : res[4],
                "tov" : res[5],
                "fg"  : res[0],
                "model_class" : model_classification,
                "model_reg" : model_regression
            }
            print(res)

    context = {
        'form': form,
        "Player" : Player
    }
    return HttpResponse(template.render(context, request))

def nba_classification(request):
    template = loader.get_template('web/nba_classification.html')
    form = PlayerStatsForm()
    Player = {}
    if request.method == 'POST':
        form = PlayerStatsForm(request.POST)
        print("post")
        if form.is_valid():
            print("form valid")
            Model = form.cleaned_data["model"]
            name = form.cleaned_data["name"]
            g = form.cleaned_data["game"]
            pts = form.cleaned_data["pts"]
            ast = form.cleaned_data["ast"]
            reb = form.cleaned_data["reb"]
            stl = form.cleaned_data["stl"]
            blk = form.cleaned_data["blk"]
            tov = form.cleaned_data["tov"]
            fg = form.cleaned_data["fgp"]

            W = Weight.objects.filter(model=Model)
            w_list = [item.value for item in W]
            PlayerData = [g, fg, reb, ast, stl, blk, tov, pts]
            ModelCarac = [Model.inputs, Model.neurons, Model.layers, 5]
            #print(PlayerData)
            res = predictMLP(w_list, PlayerData, ModelCarac)
            class_predicted = res.index(max(res)) + 1
            print(res)
            Player = {
                "name" : name,
                "class" : class_predicted,
                "model" : Model
            }

    context = {
        'form'   : form,
        "Player" : Player
    }
    return HttpResponse(template.render(context, request))

def ncaa_regression(request):
    template = loader.get_template('web/ncaa_regression.html')
    form = PlayerStatsRegForm()
    Player = {}
    if request.method == 'POST':
        form = PlayerStatsRegForm(request.POST)
        print("post")
        if form.is_valid():
            print("form valid")
            Model = form.cleaned_data["model"]
            name = form.cleaned_data["name"]
            pts = form.cleaned_data["pts"]
            ast = form.cleaned_data["ast"]
            reb = form.cleaned_data["reb"]
            stl = form.cleaned_data["stl"]
            blk = form.cleaned_data["blk"]
            tov = form.cleaned_data["tov"]
            fg = form.cleaned_data["fgp"]

            W = WeightReg.objects.filter(model=Model)
            w_list = [item.value for item in W]
            PlayerData = [fg, reb, ast, stl, blk, tov, pts]
            ModelCarac = [Model.inputs, Model.neurons, Model.layers, 7]
            print(ModelCarac)
            #print(PlayerData)
            res = predictRegressionMLP(w_list, PlayerData, ModelCarac)
            Player = {
                "name" : name,
                "pts" : res[6],
                "ast" : res[2],
                "reb" : res[1],
                "stl" : res[3],
                "blk" : res[4],
                "tov" : res[5],
                "fg"  : res[0],
                "model" : Model
            }
            print(res)

    context = {
        'form': form,
        'Player' : Player
    }
    return HttpResponse(template.render(context, request))

def dataset(request):
    template = loader.get_template('web/dataset.html')
    models = ModelX.objects.all()
    #weights = Weight.objects.all()
    if request.method == 'POST':
        # create a form instance and populate it with data from the request:
        form = ModelXForm(request.POST)
        # check whether it's valid:
        if form.is_valid():
            print("Saving model")
            inputs = form.cleaned_data['inputs']
            name = form.cleaned_data['name']
            layers = form.cleaned_data['layers']
            neurons = form.cleaned_data['neurons']
            iterations = form.cleaned_data['iterations']
            taux_app = form.cleaned_data['taux_app']
            img = "./web/templates/images/"+name+".png"
            #dataset = form.cleaned_data['dataset']
            #print(dataset)
            print("call dataset")
            w, divergence = trainMLP(inputs, layers, neurons, iterations, taux_app)
            accuracy = MLPAccuracy(name)
            print(w)
            m = ModelX(name=name, inputs=inputs, layers=layers, neurons=neurons, iterations=iterations, taux_app=taux_app, img=img, accuracy=accuracy, divergence=divergence)
            m.save()
            for item in w:
                w = Weight(value=item, model=m)
                w.save()

            context = {
                'success': True,
                'form' : ModelXForm(),
                'models' : models,
                # 'weights' : weights
            }
            return HttpResponse(template.render(context, request))

    # if a GET (or any other method) we'll create a blank form
    else:
        form = ModelXForm()
    context = {
        'form': form,
        'models' : models,
        # 'weights' : weights
    }
    return HttpResponse(template.render(context, request))

def model_regression(request):
    template = loader.get_template('web/model_regression.html')
    models = ModelXReg.objects.all()
    #weights = WeightReg.objects.all()
    if request.method == 'POST':
        # create a form instance and populate it with data from the request:
        form = ModelXRegForm(request.POST)
        # check whether it's valid:
        if form.is_valid():
            print("Saving model")
            inputs = form.cleaned_data['inputs']
            name = form.cleaned_data['name']
            layers = form.cleaned_data['layers']
            neurons = form.cleaned_data['neurons']
            iterations = form.cleaned_data['iterations']
            taux_app = form.cleaned_data['taux_app']
            img = "./static/models/"+name+".png"
            #dataset = form.cleaned_data['dataset']
            #print(dataset)
            print("call dataset")
            w = trainRegressionMLP(inputs, layers, neurons, iterations, taux_app)
            accuracy = MLPAccuracy(name)
            print(w)
            m = ModelXReg(name=name, inputs=inputs, layers=layers, neurons=neurons, iterations=iterations, taux_app=taux_app, img=img, accuracy=accuracy)
            m.save()
            for item in w:
                w = WeightReg(value=item, model=m)
                w.save()

            context = {
                'success': True,
                'form' : ModelXRegForm(),
                'models' : models,
                # 'weights' : weights
            }
            return HttpResponse(template.render(context, request))

    # if a GET (or any other method) we'll create a blank form
    else:
        form = ModelXRegForm()
    context = {
        'form': form,
        'models' : models,
        # 'weights' : weights
    }
    return HttpResponse(template.render(context, request))

def delete_model(request, id):
    ModelX.objects.get(pk=id).delete()
    return redirect('dataset')

def delete_model_reg(request, id):
    ModelXReg.objects.get(pk=id).delete()
    return redirect('model_regression')

def upload_csv(request):
	data = {}
	if "GET" == request.method:
		return render(request, "web/dataset.html", data)
    # if not GET, then proceed
	try:
		csv_file = request.FILES["csv_file"]
		if not csv_file.name.endswith('.csv'):
			messages.error(request,'File is not CSV type')
			return HttpResponseRedirect(reverse("web:upload_csv"))
        #if file is too large, return
		if csv_file.multiple_chunks():
			messages.error(request,"Uploaded file is too big (%.2f MB)." % (csv_file.size/(1000*1000),))
			return HttpResponseRedirect(reverse("web:upload_csv"))

		file_data = csv_file.read().decode("utf-8")

		lines = file_data.split("\n")
		#loop over the lines and save them in db. If error , store as string and then display
		for line in lines:
			fields = line.split(",")
			data_dict = {}
			data_dict["name"] = fields[0]
			data_dict["start_date_time"] = fields[1]
			data_dict["end_date_time"] = fields[2]
			data_dict["notes"] = fields[3]
			try:
				form = EventsForm(data_dict)
				if form.is_valid():
					form.save()
				else:
					logging.getLogger("error_logger").error(form.errors.as_json())
			except Exception as e:
				logging.getLogger("error_logger").error(repr(e))
				pass

	except Exception as e:
		logging.getLogger("error_logger").error("Unable to upload file. "+repr(e))
		messages.error(request,"Unable to upload file. "+repr(e))

	return HttpResponseRedirect(reverse("web:upload_csv"))
