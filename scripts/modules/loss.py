import torch
import torch.nn.functional as F

def get_many_text_features(model, tokenizer, texts):
  tokenized_text = tokenizer(texts).to("cuda")
  text_features = model.encode_text(tokenized_text)
  return text_features

def get_many_image_features(model, batch_of_images, vision_model):
  inputs = batch_of_images.to("cuda")
  
  vision_model.eval()
  for p in vision_model.parameters():
    p.requires_grad_(False)
  vision_out = vision_model.vision_model(
      pixel_values        = inputs,
      output_hidden_states = True,   
      return_dict          = True,
      interpolate_pos_encoding = True
  )

  sequence = vision_out.hidden_states[-1]

  image_features = sequence

  proj_layer = vision_model.visual_projection
  image_features = proj_layer(image_features)  
  image_features = image_features / image_features.norm(dim=-1, keepdim=True) 
  return image_features

def loss_between_images_and_text(
  model,
  vision_model,
  batch_of_images, #[batch, 3, 224, 224]
  text_features, #[number of texts, 512]
  alpha = 0.3
  ):

  text_features_normed = text_features / text_features.norm(dim=-1, keepdim=True) 
  image_features = get_many_image_features(model, batch_of_images, vision_model)
  
  text_features_normed = text_features_normed.expand(32,50,512)

  scores = F.cosine_similarity(image_features, text_features_normed, dim=-1)

  cls_score = scores[:,0]
  patch_score = scores[:,1:].mean(dim=-1)

  return alpha * cls_score.mean() + (1-alpha) * patch_score.mean()