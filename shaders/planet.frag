#version 330 core
in vec3 FragPos;
in vec3 Normal;
in vec2 TexCoord;
in vec4 FragPosLightSpace;

out vec4 FragColor;

uniform sampler2D diffuseMap;
uniform sampler2D shadowMap;
uniform vec3 lightDir;
uniform vec3 lightColor;
uniform vec3 viewPos;
uniform bool useTexture;
uniform bool isEmissive;

float shadowCalc(vec4 fragPosLightSpace, vec3 normal, vec3 ldir){
    vec3 projCoords = fragPosLightSpace.xyz / fragPosLightSpace.w;
    projCoords = projCoords * 0.5 + 0.5;
    if (projCoords.z > 1.0) return 0.0;
    float currentDepth = projCoords.z;
    float bias = max(0.002 * (1.0 - dot(normalize(normal), normalize(-ldir))), 0.001);
    float shadow = 0.0;
    vec2 texelSize = 1.0 / textureSize(shadowMap, 0);
    for(int x=-1;x<=1;++x)
    for(int y=-1;y<=1;++y){
        float pcfDepth = texture(shadowMap, projCoords.xy + vec2(x,y)*texelSize).r;
        shadow += (currentDepth - bias > pcfDepth ? 1.0 : 0.0);
    }
    shadow /= 9.0;
    return shadow;
}

void main(){
    vec3 baseColor = useTexture ? texture(diffuseMap, TexCoord).rgb : vec3(1.0);
    if (isEmissive){
        FragColor = vec4(baseColor * 1.2, 1.0);
        return;
    }
    vec3 N = normalize(Normal);
    vec3 L = normalize(-lightDir);
    vec3 V = normalize(viewPos - FragPos);
    vec3 H = normalize(L + V);

    float diff = max(dot(N,L), 0.0);
    float spec = pow(max(dot(N,H), 0.0), 64.0);

    float shadow = shadowCalc(FragPosLightSpace, N, lightDir);
    vec3 ambient = 0.15 * baseColor;
    vec3 diffuse = (1.0 - shadow) * diff * baseColor * lightColor;
    vec3 specular = (1.0 - shadow) * 0.5 * spec * lightColor;

    vec3 color = ambient + diffuse + specular;
    FragColor = vec4(color, 1.0);
}
